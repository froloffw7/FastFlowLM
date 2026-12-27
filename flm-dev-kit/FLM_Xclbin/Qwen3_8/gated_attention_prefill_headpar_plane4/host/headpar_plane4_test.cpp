// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
//
// Standalone NPU driver + plane4 CPU reference for the head-parallel plane4
// prefill/verify core (L <= 8). Runs the requested L/L_valid grid, packs the
// synthetic bf16 K/V into an exact plane4 cache, rotates q into the codebook
// domain, dispatches the bitstream and compares every head against the CPU
// plane4 attention reference.

#include <bits/stdc++.h>
#include "typedef.hpp"
#include "npu_utils/npu_utils.hpp"
#include "tq4/tq4_plane4.hpp"

static constexpr int HEAD_DIM       = 256;
static constexpr int NUM_ATTN_HEADS = 24;
static constexpr int NUM_KV_HEADS   = 4;
static constexpr float ATTN_SCALE   = 0.0625f;
static constexpr int DQ = HEAD_DIM * NUM_ATTN_HEADS;
static constexpr int DK = HEAD_DIM * NUM_KV_HEADS;
static constexpr int Q_CHUNK = 64, KV_CHUNK = 128;
static constexpr int PAD_ROWS = 64;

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
static const int HUB_MEMBER[2][3] = {{0, 1, 2}, {3, 4, 5}};

// Per-build RTP addresses (same as attention_prefill_headpar).
static constexpr uint32_t HP_BEGIN = 57600, HP_CHUNKS = 11392,
                          HP_WINDOW = 43136, HP_VALID = 57632;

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

static void gen_headpar_plane4_seq(npu_sequence* seq, int L_begin, int L_valid,
                                   int MAX_L) {
    const size_t v_plane = (size_t)MAX_L * 528;   // bytes
    const int kv_blocks  = (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK;
    const int nchunks    = kv_blocks * 8;
    if (nchunks > 1024)
        throw std::runtime_error("plane4 test: nchunks exceeds one BD dim");

    seq->clear_cmds();

    for (int c = 0; c < NUM_COLS; c++)
        for (int row = 2; row < 6; row++) {
            npu_tiles t = get_tile(row, COL_HW[c]);
            seq->rtp_write(t, HP_BEGIN,  (uint32_t)L_begin);
            seq->rtp_write(t, HP_CHUNKS, 1);
            seq->rtp_write(t, HP_WINDOW, (uint32_t)MAX_L);
            seq->rtp_write(t, HP_VALID,  (uint32_t)L_valid);
        }

    // q blocks at the two hub shims, in the memtile's inbound-chain order.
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

    // Per compute column: o descriptors first, then plane4 K/V chunks.
    // Each 4224-B plane4 column chunk is read as two 2112-B runs with a
    // group stride of 8448 B.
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
            const int p4col = s.kvh / 2;
            const uint32_t k_base = (uint32_t)((size_t)p4col * 4224);
            seq->npu_dma_memcpy_nd(
                1, 2, MM2S, shim,
                (npu_bd_id)sp, it_channel_0,
                {0, 0, 0, k_base},
                {1, (uint32_t)nchunks, 2, 2112},
                {0, 8448, 2112, 1},
                -1, 0, false);
            seq->npu_dma_memcpy_nd(
                1, 2, MM2S, shim,
                (npu_bd_id)(2 + sp), it_channel_1,
                {0, 0, 0, (uint32_t)v_plane + k_base},
                {1, (uint32_t)nchunks, 2, 2112},
                {0, 8448, 2112, 1},
                -1, 0, false);
        }
    }

    for (int c = 0; c < NUM_COLS; c++) {
        const npu_tiles shim = get_tile(0, COL_HW[c]);
        for (int sp = 0; sp < 2 && COL_SUB[c][sp].nheads > 0; sp++)
            seq->npu_dma_wait(shim, S2MM, it_channel_0);
    }
    seq->cmds2seq();
}

// Decode one plane4 row to the rotated domain (centroids * rms_float).
static void decode_row_rot(const uint8_t* bo, const flm::tq4::plane4_layout<256, 4>& lay,
                           int t, int h, bool is_v, float* out) {
    const uint8_t* codes = is_v ? lay.v_codes_at(const_cast<uint8_t*>(bo), t, h)
                                : lay.k_codes_at(const_cast<uint8_t*>(bo), t, h);
    uint16_t rms_q = is_v ? *lay.v_rms_ptr(const_cast<uint8_t*>(bo), t, h)
                          : *lay.k_rms_ptr(const_cast<uint8_t*>(bo), t, h);
    const float rms = flm::tq4::q16_to_rms(rms_q);
    for (int d = 0; d < HEAD_DIM; d++) {
        const int code = (codes[d >> 1] >> (4 * (d & 1))) & 0xF;
        out[d] = flm::tq4::CB[code] * rms;
    }
}

struct Metrics { double cosine = 0, max_abs = 0, mean_abs = 0, rel_l2 = 0; };

static Metrics compare(const std::vector<float>& got, const std::vector<float>& ref) {
    double dot = 0, na = 0, nb = 0, err2 = 0, ref2 = 0, maxabs = 0, sumabs = 0;
    for (size_t i = 0; i < got.size(); i++) {
        const double a = got[i], b = ref[i];
        dot += a * b; na += a * a; nb += b * b;
        const double e = a - b;
        err2 += e * e; ref2 += b * b;
        maxabs = std::max(maxabs, std::fabs(e));
        sumabs += std::fabs(e);
    }
    Metrics m;
    m.cosine = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
    m.max_abs = maxabs;
    m.mean_abs = sumabs / (double)got.size();
    m.rel_l2 = std::sqrt(err2 / (ref2 + 1e-30));
    return m;
}

static bool run_case(npu_app& app, int L, int L_valid, int verbose) {
    const int L_begin = L - L_valid;
    const int kv_blocks = (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK;
    const int MAX_L = std::max(16, kv_blocks * KV_CHUNK);
    const auto lay = flm::tq4::plane4_layout<256, 4>::build(MAX_L);

    std::vector<bf16> qh, kh, vh;
    synth(MAX_L, 32, qh, kh, vh);

    // q rows in the TQ4 codebook domain (same rotation as prefill_attn_op).
    std::vector<bf16> qpad((size_t)PAD_ROWS * DQ);
    for (int r = 0; r < PAD_ROWS; r++) {
        const int t = L_begin + (r < L_valid ? r : L_valid - 1);
        for (int h = 0; h < NUM_ATTN_HEADS; h++) {
            float vv[HEAD_DIM];
            const bf16* src = qh.data() + (size_t)t * DQ + (size_t)h * HEAD_DIM;
            for (int c = 0; c < HEAD_DIM; c++) vv[c] = (float)src[c];
            flm::tq4::to_domain(vv, HEAD_DIM, flm::tq4::SEED);
            bf16* dst = qpad.data() + (size_t)r * DQ + (size_t)h * HEAD_DIM;
            for (int c = 0; c < HEAD_DIM; c++) dst[c] = (bf16)vv[c];
        }
    }

    // Plane4 cache (K plane then V plane) from the synthetic bf16 cache.
    std::vector<uint16_t> kbits((size_t)MAX_L * DK), vbits((size_t)MAX_L * DK);
    {
        const uint16_t* ks = reinterpret_cast<const uint16_t*>(kh.data());
        const uint16_t* vs = reinterpret_cast<const uint16_t*>(vh.data());
        std::copy(ks, ks + kbits.size(), kbits.begin());
        std::copy(vs, vs + vbits.size(), vbits.begin());
    }
    std::vector<uint8_t> cache(lay.bytes());
    flm::tq4::pack_plane_bf16(lay, kbits.data(), MAX_L,
                              flm::tq4::SEED, flm::tq4::CB, cache.data());
    flm::tq4::pack_plane_v_bf16(lay, vbits.data(), MAX_L,
                                flm::tq4::SEED, flm::tq4::CB, cache.data());

    buffer<bf16> q_bo = app.create_bo_buffer<bf16>((size_t)PAD_ROWS * DQ);
    buffer<bf16> o_bo = app.create_bo_buffer<bf16>((size_t)PAD_ROWS * DQ);
    buffer<bf16> c_bo = app.create_bo_buffer<bf16>((size_t)lay.bytes() / 2);
    q_bo.copy_from(qpad);
    q_bo.sync_to_device();
    std::memcpy(c_bo.data(), cache.data(), cache.size());
    c_bo.sync_to_device();
    o_bo.memset((bf16)0);
    o_bo.sync_to_device();

    gen_headpar_plane4_seq(app.seq(), L_begin, L_valid, MAX_L);
    auto t0 = std::chrono::steady_clock::now();
    auto st = app(o_bo, q_bo, c_bo);
    auto t1 = std::chrono::steady_clock::now();
    if (st != ERT_CMD_STATE_COMPLETED) {
        std::cout << "  L=" << L << " L_valid=" << L_valid
                  << " dispatch state=" << (int)st << " FAILED\n";
        return false;
    }
    o_bo.sync_from_device();
    std::vector<bf16> oh((size_t)PAD_ROWS * DQ);
    std::memcpy(oh.data(), o_bo.data(), oh.size() * sizeof(bf16));

    // CPU plane4 reference: decode K/V in the rotated domain, causal softmax
    // in fp32, then inverse-domain WHT on the weighted V sum.
    std::vector<float> krot((size_t)MAX_L * NUM_KV_HEADS * HEAD_DIM);
    std::vector<float> vrot((size_t)MAX_L * NUM_KV_HEADS * HEAD_DIM);
    for (int t = 0; t < MAX_L; t++)
        for (int h = 0; h < NUM_KV_HEADS; h++) {
            decode_row_rot(cache.data(), lay, t, h, false,
                           krot.data() + ((size_t)t * NUM_KV_HEADS + h) * HEAD_DIM);
            decode_row_rot(cache.data(), lay, t, h, true,
                           vrot.data() + ((size_t)t * NUM_KV_HEADS + h) * HEAD_DIM);
        }

    std::vector<float> ref((size_t)L_valid * DQ, 0.0f);
#pragma omp parallel for collapse(2) schedule(static)
    for (int r = 0; r < L_valid; r++) {
        for (int h = 0; h < NUM_ATTN_HEADS; h++) {
            const int kvh = h / (NUM_ATTN_HEADS / NUM_KV_HEADS);
            const int q_abs = L_begin + r;
            const int nkey = q_abs + 1;
            std::vector<float> qv(HEAD_DIM);
            const bf16* qrow = qpad.data() + (size_t)r * DQ + (size_t)h * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; d++) qv[d] = (float)qrow[d];
            std::vector<float> s(nkey);
            float smax = -INFINITY;
            for (int j = 0; j < nkey; j++) {
                const float* kv = krot.data() +
                    ((size_t)j * NUM_KV_HEADS + kvh) * HEAD_DIM;
                float acc = 0.0f;
                for (int d = 0; d < HEAD_DIM; d++) acc += qv[d] * kv[d];
                float sc = acc * ATTN_SCALE;
                s[j] = sc;
                smax = std::max(smax, sc);
            }
            float sum = 0.0f;
            for (int j = 0; j < nkey; j++) {
                s[j] = std::exp(s[j] - smax);
                sum += s[j];
            }
            const float inv = 1.0f / sum;
            float y[HEAD_DIM];
            for (int d = 0; d < HEAD_DIM; d++) y[d] = 0.0f;
            for (int j = 0; j < nkey; j++) {
                const float p = s[j] * inv;
                const float* vv = vrot.data() +
                    ((size_t)j * NUM_KV_HEADS + kvh) * HEAD_DIM;
                for (int d = 0; d < HEAD_DIM; d++) y[d] += p * vv[d];
            }
            flm::tq4::from_domain(y, HEAD_DIM, flm::tq4::SEED);
            float* out = ref.data() + (size_t)r * DQ + (size_t)h * HEAD_DIM;
            for (int d = 0; d < HEAD_DIM; d++) out[d] = y[d];
        }
    }

    std::vector<float> got((size_t)L_valid * DQ);
    for (size_t i = 0; i < got.size(); i++) got[i] = (float)oh[i];
    const Metrics m = compare(got, ref);
    const double ms = std::chrono::duration<double>(t1 - t0).count() * 1e3;
    if (std::getenv("HEADPAR_P4_DEBUG")) {
        std::cout << "  per-head cosine row0:";
        for (int h = 0; h < NUM_ATTN_HEADS; h++) {
            double d = 0, x = 0, y = 0;
            for (int k = 0; k < HEAD_DIM; k++) {
                const double a = got[h * HEAD_DIM + k];
                const double b = ref[h * HEAD_DIM + k];
                d += a * b; x += a * a; y += b * b;
            }
            std::cout << " " << h << "=" << std::fixed << std::setprecision(3)
                      << d / (std::sqrt(x) * std::sqrt(y) + 1e-30);
        }
        std::cout << std::endl;
        std::cout << "  first got:";
        for (int k = 0; k < 8; k++) std::cout << " " << got[k];
        std::cout << "\n  first ref:";
        for (int k = 0; k < 8; k++) std::cout << " " << ref[k];
        std::cout << std::endl;
    }
    const bool ok = m.cosine > 0.98 && m.max_abs < 0.15;
    if (verbose > 1 || !ok) {
        std::cout << "  L=" << L << " L_valid=" << L_valid
                  << " L_begin=" << L_begin << " MAX_L=" << MAX_L
                  << " cos=" << std::fixed << std::setprecision(6) << m.cosine
                  << " max_abs=" << std::setprecision(6) << m.max_abs
                  << " mean_abs=" << m.mean_abs << " rel_l2=" << m.rel_l2
                  << " dev=" << std::setprecision(3) << ms << "ms"
                  << (ok ? " PASS" : " FAIL") << std::endl;
    } else {
        std::cout << "  L=" << L << " L_valid=" << L_valid
                  << " L_begin=" << L_begin << " MAX_L=" << MAX_L
                  << " cos=" << std::fixed << std::setprecision(6) << m.cosine
                  << " max_abs=" << std::setprecision(6) << m.max_abs
                  << " dev=" << std::setprecision(3) << ms << "ms"
                  << (ok ? " PASS" : " FAIL") << std::endl;
    }
    return ok;
}

int main(int argc, char** argv) {
    const char* xcl_env = std::getenv("HEADPAR_P4_XCLBIN");
    const std::string xcl = xcl_env && *xcl_env ? xcl_env
        : "build/headpar_plane4/xclbins/attn.xclbin";
    if (!std::ifstream(xcl).good()) {
        std::cerr << "xclbin not found: " << xcl << std::endl;
        return 1;
    }

    xrt::device dev(0);
    npu_xclbin_manager mgr(npu_device::device_npu2, &dev, false);
    npu_app_manager* am = mgr.register_xclbin(xcl);
    npu_app app = am->create_app();

    std::vector<std::pair<int, int>> cases;
    if (argc >= 3) {
        cases.push_back({atoi(argv[1]), atoi(argv[2])});
    } else {
        for (int L : {16, 17, 128, 256})
            for (int L_valid : {1, 4, 8})
                if (L_valid <= L) cases.push_back({L, L_valid});
    }

    std::cout << "headpar_plane4_test: " << cases.size() << " case(s), xclbin "
              << xcl << std::endl;
    int fails = 0;
    for (auto [L, L_valid] : cases) {
        if (!run_case(app, L, L_valid, argc >= 3 ? 2 : 1)) fails++;
    }
    if (fails) {
        std::cout << "FAILED: " << fails << " case(s)\n";
        return 2;
    }
    std::cout << "PASSED: all " << cases.size()
              << " plane4 cases within cosine / max_abs gates\n";
    return 0;
}
