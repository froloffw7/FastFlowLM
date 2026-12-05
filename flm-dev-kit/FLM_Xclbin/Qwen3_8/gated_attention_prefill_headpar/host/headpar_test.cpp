// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
//
// Standalone driver for the head-parallel prefill core. Same bitstream the
// engine uses, with a synthetic q/K/V cache, plus the lq=8 bitstream on the
// same inputs: the gate is that every head's o is bit for bit the lq=8 core's.

#include <bits/stdc++.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "metrices.hpp"
#include "cpu_ref_attention.hpp"

static constexpr int HEAD_DIM       = 256;
static constexpr int NUM_ATTN_HEADS = 24;
static constexpr int NUM_KV_HEADS   = 4;
static constexpr float ATTN_SCALE   = 0.0625f;
static constexpr int DQ = HEAD_DIM * NUM_ATTN_HEADS;
static constexpr int DK = HEAD_DIM * NUM_KV_HEADS;

static constexpr int Q_CHUNK = 64, KV_CHUNK = 128;
static constexpr int PAD_ROWS = 64;

// Head map: six compute columns (hardware 0,1,2,4,5,6), one or two KV-head
// sub-passes each.
struct SubPass { int head0, nheads, kvh; };
static const int NUM_COLS = 6;
static const int COL_HW[NUM_COLS] = {0, 1, 2, 4, 5, 6};
static const SubPass COL_SUB[NUM_COLS][2] = {
    {{0, 4, 0}, {-1, 0, -1}},
    {{4, 2, 0}, {6, 2, 1}},
    {{8, 4, 1}, {-1, 0, -1}},
    {{12, 4, 2}, {-1, 0, -1}},
    {{16, 2, 2}, {18, 2, 3}},
    {{20, 4, 3}, {-1, 0, -1}},
};
static const int HUB_HW[2] = {3, 7};
static const int HUB_MEMBER[2][3] = {{0, 1, 2}, {3, 4, 5}};   // logical columns

// Per-build RTP addresses.
static constexpr uint32_t HP_BEGIN = 57600, HP_CHUNKS = 11392,
                          HP_WINDOW = 43136, HP_VALID = 57632;
// The lq=8 bitstream the engine registers.
static constexpr uint32_t LQ_BEGIN = 13312, LQ_CHUNKS = 24832,
                          LQ_WINDOW = 41088, LQ_VALID = 57472;

// GPU-of-truth-in-a-file: the synthetic generator from the unit's old host.cpp.
static void synth(int L, unsigned seed, std::vector<bf16>& q, std::vector<bf16>& k,
                  std::vector<bf16>& v) {
    const int RANK = 8;
    std::mt19937 rng(seed);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    std::vector<float> topic((size_t)L * RANK);
    for (auto& x : topic) x = gauss(rng);
    std::vector<float> qb((size_t)NUM_ATTN_HEADS * RANK * HEAD_DIM);
    std::vector<float> kb((size_t)NUM_KV_HEADS * RANK * HEAD_DIM);
    for (auto& x : qb) x = gauss(rng) * 0.25f;
    for (auto& x : kb) x = gauss(rng) * 0.25f;
    q.assign((size_t)L * DQ, (bf16)0);
    k.assign((size_t)L * DK, (bf16)0);
    v.assign((size_t)L * DK, (bf16)0);
    const float noise_amp = 0.15f, sig_amp = 0.06f;
    for (int t = 0; t < L; t++) {
        const float* tc = topic.data() + (size_t)t * RANK;
        for (int h = 0; h < NUM_ATTN_HEADS; h++) {
            bf16* dst = q.data() + (size_t)t * DQ + (size_t)h * HEAD_DIM;
            const float* bas = qb.data() + (size_t)h * RANK * HEAD_DIM;
            for (int i = 0; i < HEAD_DIM; i++) {
                float acc = 0;
                for (int r = 0; r < RANK; r++) acc += tc[r] * bas[(size_t)r * HEAD_DIM + i];
                dst[i] = (bf16)(sig_amp * acc + noise_amp * gauss(rng));
            }
        }
        for (int h = 0; h < NUM_KV_HEADS; h++) {
            bf16* kd = k.data() + (size_t)t * DK + (size_t)h * HEAD_DIM;
            bf16* vd = v.data() + (size_t)t * DK + (size_t)h * HEAD_DIM;
            const float* bas = kb.data() + (size_t)h * RANK * HEAD_DIM;
            for (int i = 0; i < HEAD_DIM; i++) {
                float acc = 0;
                for (int r = 0; r < RANK; r++) acc += tc[r] * bas[(size_t)r * HEAD_DIM + i];
                kd[i] = (bf16)(sig_amp * acc + noise_amp * gauss(rng));
                vd[i] = (bf16)(0.5f * gauss(rng));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Head-parallel sequence: one round, one dispatch.
// ---------------------------------------------------------------------------
static void gen_headpar_seq(npu_sequence* seq, int L_begin, int L_valid,
                            int MAX_L) {
    const size_t kv_row  = (size_t)HEAD_DIM * NUM_KV_HEADS;
    const size_t v_plane = (size_t)MAX_L * kv_row;
    const int kv_blocks  = (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK;

    seq->clear_cmds();

    for (int c = 0; c < NUM_COLS; c++)
        for (int row = 2; row < 6; row++) {
            npu_tiles t = get_tile(row, COL_HW[c]);
            seq->rtp_write(t, HP_BEGIN,  (uint32_t)L_begin);
            seq->rtp_write(t, HP_CHUNKS, 1);
            seq->rtp_write(t, HP_WINDOW, (uint32_t)MAX_L);
            seq->rtp_write(t, HP_VALID,  (uint32_t)L_valid);
        }

    // q blocks at the two hub shims, in the memtile's inbound-chain order:
    // member column ascending, then sub-pass.
    for (int hh = 0; hh < 2; hh++) {
        int id = 0;
        for (int mi = 0; mi < 3; mi++) {
            const int c = HUB_MEMBER[hh][mi];
            for (int sp = 0; sp < 2 && COL_SUB[c][sp].nheads > 0; sp++) {
                const int head0 = COL_SUB[c][sp].head0;
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), 1, MM2S, get_tile(0, HUB_HW[hh]),
                    (npu_bd_id)id, it_channel_0,
                    {0, 0, 0, (uint32_t)((size_t)head0 * HEAD_DIM)},
                    {1, 4, 8, (uint32_t)HEAD_DIM},
                    {0, (uint32_t)HEAD_DIM, (uint32_t)DQ, 1},
                    -1, 0, false);
                id++;
            }
        }
    }

    // Per compute column: o first (each sub-pass gets its own BD id, 4/5), then
    // K (0/1) and V (2/3) for the sub-pass's KV head.
    for (int c = 0; c < NUM_COLS; c++) {
        const npu_tiles shim = get_tile(0, COL_HW[c]);
        for (int sp = 0; sp < 2 && COL_SUB[c][sp].nheads > 0; sp++) {
            const SubPass& s = COL_SUB[c][sp];
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 0, S2MM, shim,
                (npu_bd_id)(4 + sp), it_channel_0,
                {0, 0, 0, (uint32_t)((size_t)s.head0 * HEAD_DIM)},
                {1, (uint32_t)s.nheads, 8, (uint32_t)HEAD_DIM},
                {0, (uint32_t)HEAD_DIM, (uint32_t)DQ, 1},
                -1, 0, true);
        }
        for (int sp = 0; sp < 2 && COL_SUB[c][sp].nheads > 0; sp++) {
            const SubPass& s = COL_SUB[c][sp];
            const size_t k_offset = (size_t)s.kvh * HEAD_DIM;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 2, MM2S, shim,
                (npu_bd_id)sp, it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_blocks, KV_CHUNK, (uint32_t)HEAD_DIM},
                {0, (uint32_t)(KV_CHUNK * kv_row), (uint32_t)kv_row, 1},
                -1, 0, false);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 2, MM2S, shim,
                (npu_bd_id)(2 + sp), it_channel_1,
                {0, 0, 0, (uint32_t)(v_plane + k_offset)},
                {1, (uint32_t)kv_blocks, KV_CHUNK, (uint32_t)HEAD_DIM},
                {0, (uint32_t)(KV_CHUNK * kv_row), (uint32_t)kv_row, 1},
                -1, 0, false);
        }
    }

    // One o wait per (column, sub-pass): the last one also implies that the
    // column's K/V and q were consumed.
    for (int c = 0; c < NUM_COLS; c++) {
        const npu_tiles shim = get_tile(0, COL_HW[c]);
        for (int sp = 0; sp < 2 && COL_SUB[c][sp].nheads > 0; sp++)
            seq->npu_dma_wait(shim, S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

// ---------------------------------------------------------------------------
// The lq=8 reference sequence, a transcription of
// prefill_attn_seq<attn_layout, 64> for one 64-row round.
// ---------------------------------------------------------------------------
static void gen_lq8_seq(npu_sequence* seq, int L_begin, int L_valid, int MAX_L) {
    const int TOKENS_PER_CT = Q_CHUNK / 8;            // 8
    const int Heads = NUM_ATTN_HEADS, KV_Heads = NUM_KV_HEADS;
    const int gqa = Heads / KV_Heads;                 // 6
    const int passes = Heads / 4;                     // 6
    const int passes_per_pair = gqa / 2;              // 3
    const size_t kv_row = (size_t)HEAD_DIM * KV_Heads;
    const size_t v_plane = (size_t)MAX_L * kv_row;
    const int kv_begin = 0;
    const int kv_end = (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK * KV_CHUNK;
    const int kv_blocks = kv_end / KV_CHUNK;

    npu_tiles IT[4][2] = {{IT0, IT1}, {IT2, IT3}, {IT4, IT5}, {IT6, IT7}};
    npu_tiles KV_IT[2] = {IT3, IT7};
    (void)kv_begin;

    seq->clear_cmds();
    for (int row = 2; row < 6; row++)
        for (int col = 0; col < 8; col++) {
            npu_tiles t = get_tile(row, col);
            seq->rtp_write(t, LQ_BEGIN,  (uint32_t)L_begin);
            seq->rtp_write(t, LQ_CHUNKS, 1);
            seq->rtp_write(t, LQ_WINDOW, (uint32_t)MAX_L);
            seq->rtp_write(t, LQ_VALID,  (uint32_t)L_valid);
        }

    for (int pass = 0; pass < passes; pass++) {
        const int pair = pass / passes_per_pair;
        const int pp   = pass % passes_per_pair;

        for (int cu = 0; cu < 4; cu++) {
            const int kvh = 2 * pair + cu / 2;
            const int head = kvh * gqa + 2 * pp + (cu & 1);

            for (int col = 0; col < 2; col++) {
                const size_t y_offset =
                    (size_t)head * HEAD_DIM
                  + (size_t)(col * TOKENS_PER_CT * 4) * HEAD_DIM * Heads;
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), 0, S2MM, IT[cu][col],
                    bd_0, it_channel_0,
                    {0, 0, 0, (uint32_t)y_offset},
                    {1, 1, (uint32_t)(4 * TOKENS_PER_CT), (uint32_t)HEAD_DIM},
                    {0, 0, (uint32_t)(HEAD_DIM * Heads), 1},
                    -1, 0, true);
            }
            const size_t q_offset = (size_t)head * HEAD_DIM;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 1, MM2S, IT[cu][0],
                bd_1, it_channel_0,
                {0, 0, 0, (uint32_t)q_offset},
                {1, 1, (uint32_t)(4 * TOKENS_PER_CT), (uint32_t)HEAD_DIM},
                {0, 0, (uint32_t)(HEAD_DIM * Heads), 1},
                -1, 0, false);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 1, MM2S, IT[cu][0],
                bd_2, it_channel_1,
                {0, 0, 0, (uint32_t)(q_offset
                      + (size_t)(4 * TOKENS_PER_CT) * HEAD_DIM * Heads)},
                {1, 1, (uint32_t)(4 * TOKENS_PER_CT), (uint32_t)HEAD_DIM},
                {0, 0, (uint32_t)(HEAD_DIM * Heads), 1},
                -1, 0, false);
        }

        for (int grp = 0; grp < 2; grp++) {
            const int kvh = 2 * pair + grp;
            const size_t k_offset = (size_t)kvh * HEAD_DIM;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 2, MM2S, KV_IT[grp],
                bd_3, it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_blocks, KV_CHUNK, (uint32_t)HEAD_DIM},
                {0, (uint32_t)(KV_CHUNK * kv_row), (uint32_t)kv_row, 1},
                -1, 0, false);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), 2, MM2S, KV_IT[grp],
                bd_4, it_channel_1,
                {0, 0, 0, (uint32_t)(v_plane + k_offset)},
                {1, (uint32_t)kv_blocks, KV_CHUNK, (uint32_t)HEAD_DIM},
                {0, (uint32_t)(KV_CHUNK * kv_row), (uint32_t)kv_row, 1},
                -1, 0, false);
        }

        // Drain the pass before the next one re-posts the same BD ids with a
        // different head mapping.
        for (int cu = 0; cu < 4; cu++)
            for (int col = 0; col < 2; col++)
                seq->npu_dma_wait(IT[cu][col], S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

// The CT's y is stored dim-tile major: tile dt holds rows 0..7 x dims dt*8..+7.
static inline size_t y_idx(int row, int d) { return (size_t)(d >> 3) * 64 + (size_t)row * 8 + (d & 7); }

int main(int argc, char** argv) {
    int L_begin = 505, L_valid = 8;
    if (argc > 1) L_begin = atoi(argv[1]);
    if (argc > 2) L_valid = atoi(argv[2]);
    const int MAX_L = [&] {
        const char* e = std::getenv("HEADPAR_MAX_L");
        if (e && *e) return std::max(atoi(e),
            ((L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK) * KV_CHUNK + 128);
        return ((L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK) * KV_CHUNK + 128;
    }();

    std::cout << "L_begin=" << L_begin << " L_valid=" << L_valid
              << " MAX_L=" << MAX_L
              << " kv_blocks=" << (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK
              << std::endl;

    std::vector<bf16> qh, kh, vh;
    synth(MAX_L, 32, qh, kh, vh);

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* amh = mgr.register_xclbin("build/headpar/xclbins/attn.xclbin");
    npu_app apph = amh->create_app();

    const char* ref_env = std::getenv("HEADPAR_LQ8_XCLBIN");
    const std::string ref_path = ref_env ? ref_env
        : "/tmp/opencode/flm_d1/xclbins/Qwen3.8-27B-NPU2/attention_prefill_lq8.xclbin";
    const bool have_ref = std::ifstream(ref_path).good();
    std::optional<npu_app> appr;
    if (have_ref) {
        npu_app_manager* amr = mgr.register_xclbin(ref_path);
        appr.emplace(amr->create_app());
    } else {
        std::cout << "lq8 reference xclbin not found (" << ref_path
                  << "); running headpar alone\n";
    }

    // q staging: 64 rows, row r is token L_begin+min(r, L-1) -- the engine's
    // padding rule.
    std::vector<bf16> qpad((size_t)PAD_ROWS * DQ);
    for (int r = 0; r < PAD_ROWS; r++) {
        const int t = L_begin + (r < L_valid ? r : L_valid - 1);
        std::memcpy(qpad.data() + (size_t)r * DQ, qh.data() + (size_t)t * DQ,
                    (size_t)DQ * sizeof(bf16));
    }

    buffer<bf16> qh_bo = apph.create_bo_buffer<bf16>((size_t)PAD_ROWS * DQ);
    buffer<bf16> oh_bo = apph.create_bo_buffer<bf16>((size_t)PAD_ROWS * DQ);
    buffer<bf16> kvh_bo = apph.create_bo_buffer<bf16>((size_t)MAX_L * DK * 2);
    qh_bo.copy_from(qpad.data(), qpad.size());
    qh_bo.sync_to_device();
    memcpy(kvh_bo.data(), kh.data(), (size_t)MAX_L * DK * sizeof(bf16));
    memcpy(kvh_bo.data() + (size_t)MAX_L * DK, vh.data(),
           (size_t)MAX_L * DK * sizeof(bf16));
    kvh_bo.sync_to_device();
    oh_bo.memset((bf16)0);
    oh_bo.sync_to_device();

    gen_headpar_seq(apph.seq(), L_begin, L_valid, MAX_L);
    std::cout << "headpar dispatching..." << std::endl;
    auto t0 = std::chrono::steady_clock::now();
    auto sth = apph(oh_bo, qh_bo, kvh_bo);
    auto t1 = std::chrono::steady_clock::now();
    std::cout << "headpar state=" << (int)sth << " device="
              << std::chrono::duration<double>(t1 - t0).count() * 1e3 << " ms"
              << std::endl;
    if (sth != ERT_CMD_STATE_COMPLETED) return 2;
    oh_bo.sync_from_device();

    std::vector<bf16> oh((size_t)PAD_ROWS * DQ);
    memcpy(oh.data(), oh_bo.data(), oh.size() * sizeof(bf16));

    bool bit_exact = false;
    std::vector<bf16> orf;
    if (have_ref) {
        buffer<bf16> qr_bo = appr->create_bo_buffer<bf16>((size_t)PAD_ROWS * DQ);
        buffer<bf16> or_bo = appr->create_bo_buffer<bf16>((size_t)PAD_ROWS * DQ);
        buffer<bf16> kvr_bo = appr->create_bo_buffer<bf16>((size_t)MAX_L * DK * 2);
        qr_bo.copy_from(qpad.data(), qpad.size());
        qr_bo.sync_to_device();
        memcpy(kvr_bo.data(), kh.data(), (size_t)MAX_L * DK * sizeof(bf16));
        memcpy(kvr_bo.data() + (size_t)MAX_L * DK, vh.data(),
               (size_t)MAX_L * DK * sizeof(bf16));
        kvr_bo.sync_to_device();
        or_bo.memset((bf16)0);
        or_bo.sync_to_device();

        gen_lq8_seq(appr->seq(), L_begin, L_valid, MAX_L);
        std::cout << "lq8 dispatching..." << std::endl;
        auto r0 = std::chrono::steady_clock::now();
        auto str = (*appr)(or_bo, qr_bo, kvr_bo);
        auto r1 = std::chrono::steady_clock::now();
        std::cout << "lq8 state=" << (int)str << " device="
                  << std::chrono::duration<double>(r1 - r0).count() * 1e3 << " ms"
                  << std::endl;
        if (str != ERT_CMD_STATE_COMPLETED) return 3;
        or_bo.sync_from_device();
        orf.assign((size_t)PAD_ROWS * DQ, (bf16)0);
        memcpy(orf.data(), or_bo.data(), orf.size() * sizeof(bf16));

        long bad = 0, first = -1;
        for (int r = 0; r < L_valid; r++)
            for (int i = 0; i < DQ; i++) {
                const size_t idx = (size_t)r * DQ + i;
                if (oh[idx] != orf[idx]) {
                    if (first < 0) first = (long)idx;
                    bad++;
                }
            }
        std::cout << "[headpar vs lq8] mismatches=" << bad << " of "
                  << (long)L_valid * DQ;
        if (first >= 0) {
            const size_t idx = (size_t)first;
            std::cout << "  first idx=" << idx << " (row " << idx / DQ
                      << " head " << (idx % DQ) / HEAD_DIM
                      << " dim " << (idx % HEAD_DIM) << "): headpar "
                      << (float)oh[idx] << " lq8 " << (float)orf[idx];
        }
        std::cout << std::endl;
        bit_exact = (bad == 0);
    }

    // Sanity against the CPU reference (cosine; the bf16 family does not reach
    // fp32, see PROJECT_CONTEXT).
    cpu_ref::attn_geometry geo{HEAD_DIM, NUM_ATTN_HEADS, NUM_KV_HEADS, ATTN_SCALE};
    std::vector<float> ref((size_t)L_valid * DQ);
    double eff = 0;
    cpu_ref::gqa_attention(qh.data() + (size_t)L_begin * DQ, kh.data(), vh.data(),
                           ref.data(), geo, L_begin, L_valid, 0, &eff);
    std::vector<float> of((size_t)L_valid * DQ);
    for (size_t i = 0; i < of.size(); i++) of[i] = (float)oh[i];
    buffer<bf16> on((size_t)L_valid * DQ), rn((size_t)L_valid * DQ);
    for (size_t i = 0; i < of.size(); i++) { on[i] = oh[i]; rn[i] = ref[i]; }
    auto m = get_error_metrics(on, rn);
    print_error_metrics(m);
    std::cout << "eff_keys=" << eff << std::endl;

    if (have_ref) {
        std::vector<float> refh((size_t)L_valid * DQ);
        for (size_t i = 0; i < refh.size(); i++) refh[i] = (float)orf[i];
        double dot = 0, na = 0, nb = 0;
        for (size_t i = 0; i < refh.size(); i++) {
            const double a = of[i], b = refh[i];
            dot += a * b; na += a * a; nb += b * b;
        }
        std::cout << "[headpar vs lq8] cosine "
                  << dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30) << "\n";
        std::cout << "per-head cosine (headpar vs lq8), row 0:";
        for (int h = 0; h < NUM_ATTN_HEADS; h++) {
            double d = 0, x = 0, y = 0;
            for (int k = 0; k < HEAD_DIM; k++) {
                const double a = of[h * HEAD_DIM + k];
                const double b = refh[h * HEAD_DIM + k];
                d += a * b; x += a * a; y += b * b;
            }
            std::cout << " " << h << "=" << std::fixed << std::setprecision(3)
                      << d / (std::sqrt(x) * std::sqrt(y) + 1e-30);
        }
        std::cout << std::endl;
    }

    if (have_ref && !bit_exact) {
        std::cout << "GATE FAILED: headpar is not bit-identical to lq8\n";
        return 1;
    }
    std::cout << (have_ref ? "GATE PASSED: bit-identical to lq8\n"
                           : "headpar ran (no lq8 reference)\n");
    return 0;
}
