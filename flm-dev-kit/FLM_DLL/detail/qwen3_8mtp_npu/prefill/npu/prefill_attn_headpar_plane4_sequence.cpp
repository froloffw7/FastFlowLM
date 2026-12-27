// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file prefill/npu/prefill_attn_headpar_plane4_sequence.cpp
/// \brief The head-parallel plane4 core's dispatch, descriptor for descriptor.
///
/// One round, one dispatch. The q and o paths are identical to the bf16
/// headpar sequence; only the K/V cache read changes. Each 16-key plane4 group
/// is one 4224-B chunk per plane4 column, read from DDR as two 2112-B runs with
/// an 8448-B group stride and a `MAX_L * 528`-byte V-plane pitch.
///
/// Long contexts exceed the 10-bit BD dimension (`nchunks > 1023`): the stream
/// is split into ranges of at most 1023 groups. K and V ranges are posted in
/// lockstep and waited on before the two per-stream BD ids are reused, so the
/// memtile's ping/pong K/V feed never desynchronises.
#include "prefill/npu/prefill_attn_headpar_plane4_sequence.hpp"

#include <stdexcept>
#include <string>

namespace q38npu {
namespace headpar_plane4_attn {

namespace {
constexpr int q_arg_id = 1;   ///< [Q_CHUNK][DQ] bf16, row 0 = token L_begin
constexpr int kv_arg_id = 2;  ///< plane4 cache: | K plane | V plane |
constexpr int o_arg_id = 0;   ///< [Q_CHUNK][DQ] bf16, same indexing

constexpr int bd_chunk_cap = 1023;   // 10-bit BD dim, 1024 wraps to zero
} // namespace

template <class Layout>
void gen_headpar_plane4_attn_seq(npu_sequence* seq, const Layout& t,
                                 int L_begin, int L_valid,
                                 const rtp_addresses& rtp) {
    const int DH       = t.DH;                    // 256
    const int Heads    = t.DQ / t.DH;             // 24 q heads
    const int KV_Heads = t.num_kv_heads;          // 4

    if (Heads != 24 || KV_Heads != 4)
        throw std::runtime_error(
            "gen_headpar_plane4_attn_seq: the head partition is not 24 q / 4 kv");
    if (L_valid <= 0 || L_valid > 8)
        throw std::runtime_error(
            "gen_headpar_plane4_attn_seq: L_valid " + std::to_string(L_valid) +
            " is outside 1..8 -- this core serves the verify batch only");
    if (L_begin < 0)
        throw std::runtime_error("gen_headpar_plane4_attn_seq: L_begin is negative");

    const int kv_blocks = (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK;
    if ((size_t)(kv_blocks * KV_CHUNK) > t.plane_rows())
        throw std::runtime_error(
            "gen_headpar_plane4_attn_seq: keys through " +
            std::to_string(kv_blocks * KV_CHUNK) + " exceed the plane's " +
            std::to_string(t.plane_rows()) + " rows");
    const uint32_t nchunks = (uint32_t)kv_blocks * 8u;   // 16-key groups
    const uint32_t v_plane = (uint32_t)(t.plane_rows() * 528);   // bytes

    seq->clear_cmds();

    // All 24 compute cores get the same four words; the hub columns have no
    // program and no RTP buffers.
    for (int c = 0; c < COLS; c++)
        for (int row = 2; row < 6; row++) {
            const npu_tiles tile = get_tile(row, col_hw[c]);
            seq->rtp_write(tile, rtp.l_begin,     (uint32_t)L_begin);
            seq->rtp_write(tile, rtp.l_chunks,    1);
            seq->rtp_write(tile, rtp.window_size, (uint32_t)t.plane_rows());
            seq->rtp_write(tile, rtp.l_valid,     (uint32_t)L_valid);
        }

    // q at the two hubs, member order then sub-pass order.
    for (int hh = 0; hh < 2; hh++) {
        const npu_tiles hub = get_tile(0, hh == 0 ? 3 : 7);
        int bd = 0;
        for (int mi = 0; mi < 3; mi++) {
            const int c = hh * 3 + mi;
            for (int sp = 0; sp < MAX_SUB && col_sub[c][sp].nheads > 0; sp++) {
                const int head0 = col_sub[c][sp].head0;
                seq->npu_dma_memcpy_nd(
                    sizeof(bf16), q_arg_id, MM2S, hub,
                    (npu_bd_id)bd, it_channel_0,
                    {0, 0, 0, (uint32_t)((size_t)head0 * DH)},
                    {1, 4, 8, (uint32_t)DH},
                    {0, (uint32_t)DH, (uint32_t)t.DQ, 1},
                    -1, 0, false);
                bd++;
            }
        }
    }

    // Per compute column: o descriptors first, then plane4 K/V streams.
    for (int c = 0; c < COLS; c++) {
        const npu_tiles shim = get_tile(0, col_hw[c]);
        for (int sp = 0; sp < MAX_SUB && col_sub[c][sp].nheads > 0; sp++) {
            const sub_pass& s = col_sub[c][sp];
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), o_arg_id, S2MM, shim,
                (npu_bd_id)(4 + sp), it_channel_0,
                {0, 0, 0, (uint32_t)((size_t)s.head0 * DH)},
                {1, (uint32_t)s.nheads, 8, (uint32_t)DH},
                {0, (uint32_t)DH, (uint32_t)t.DQ, 1},
                -1, 0, true);
        }
        for (int sp = 0; sp < MAX_SUB && col_sub[c][sp].nheads > 0; sp++) {
            const sub_pass& s = col_sub[c][sp];
            const int p4col = s.kvh / 2;
            const uint32_t k_base = (uint32_t)((size_t)p4col * 4224);
            // Each stream is at most two descriptors: every descriptor's
            // 10-bit dim1 carries at most `part` chunks, and when it repeats
            // (iteration size 8) the 20-bit iteration stride stays inside its
            // field because `part <= 496` chunks. The per-iteration stride is
            // part * 8448 B; chunks are 16-key groups.
            static const npu_bd_id k_ids[MAX_SUB][2] = {
                {bd_0, bd_6}, {bd_1, bd_7}};
            static const npu_bd_id v_ids[MAX_SUB][2] = {
                {bd_2, bd_8}, {bd_3, bd_9}};
            struct seg {
                uint32_t first_chunk;
                uint32_t part;
                uint32_t iters;
            };
            seg segs[2];
            int nsegs = 0;
            if (nchunks <= (uint32_t)bd_chunk_cap) {
                segs[nsegs++] = {0, nchunks, 1};
            } else if (kv_blocks <= 496) {
                // nchunks = 8 * kv_blocks: eight iterations of kv_blocks
                // chunks advance by kv_blocks * 8448 B each.
                segs[nsegs++] = {0, (uint32_t)kv_blocks, 8};
            } else {
                // kv_blocks up to 1023: cover whole 496-chunk iterations,
                // then one non-iterated remainder descriptor (< 496 chunks).
                const uint32_t part = 496;
                const uint32_t iters = nchunks / part;
                const uint32_t first = iters * part;
                if (iters < 1 || iters > 63)
                    throw std::runtime_error(
                        "gen_headpar_plane4_attn_seq: iteration count out of range");
                segs[nsegs++] = {0, part, iters};
                if (nchunks > first)
                    segs[nsegs++] = {first, nchunks - first, 1};
            }
            for (int sg = 0; sg < nsegs; sg++) {
                const seg& g = segs[sg];
                const uint32_t off = k_base + g.first_chunk * 8448u;
                const uint32_t iter_stride =
                    g.iters > 1 ? g.part * 8448u : 0u;
                seq->npu_dma_memcpy_nd(
                    1, kv_arg_id, MM2S, shim,
                    k_ids[sp][sg], it_channel_0,
                    {0, 0, 0, off},
                    {g.iters, g.part, 2, 2112},
                    {iter_stride, 8448, 2112, 1},
                    -1, 0, false);
                seq->npu_dma_memcpy_nd(
                    1, kv_arg_id, MM2S, shim,
                    v_ids[sp][sg], it_channel_1,
                    {0, 0, 0, (uint32_t)(v_plane + off)},
                    {g.iters, g.part, 2, 2112},
                    {iter_stride, 8448, 2112, 1},
                    -1, 0, false);
            }
        }
    }

    for (int c = 0; c < COLS; c++) {
        const npu_tiles shim = get_tile(0, col_hw[c]);
        for (int sp = 0; sp < MAX_SUB && col_sub[c][sp].nheads > 0; sp++)
            seq->npu_dma_wait(shim, S2MM, it_channel_0);
    }

    seq->cmds2seq();
}

template void gen_headpar_plane4_attn_seq<attn_layout>(
    npu_sequence*, const attn_layout&, int, int, const rtp_addresses&);

} // namespace headpar_plane4_attn
} // namespace q38npu
