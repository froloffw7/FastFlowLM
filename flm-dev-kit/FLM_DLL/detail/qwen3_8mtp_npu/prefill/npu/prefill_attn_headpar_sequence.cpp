// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file prefill/npu/prefill_attn_headpar_sequence.cpp
/// \brief The head-parallel core's dispatch, descriptor for descriptor.
///
/// One round, one dispatch. Six compute columns x four CT rows each run one q
/// head over the whole context; the hubs at columns 3 and 7 relay four-head q
/// blocks. The descriptor order must match the iron:
///
///  * q blocks arrive at each hub in (member column, sub-pass) order, the
///    memtile's inbound chain order;
///  * a compute column posts o (S2MM) first, then K and V, each sub-pass on its
///    own BD id so nothing is reprogrammed while it may be executing;
///  * one o wait per (column, sub-pass) is the dispatch barrier, and the last
///    one also implies that column's K/V and q were consumed.
#include "prefill/npu/prefill_attn_headpar_sequence.hpp"

#include "speculate/npu/mtp_weights.hpp"    // q38npu::mtp_layout, for the
                                            // explicit instantiation at the end
#include <stdexcept>
#include <string>

namespace q38npu {
namespace headpar_attn {

namespace {
constexpr int q_arg_id = 1;   ///< [Q_CHUNK][DQ] bf16, row 0 = token L_begin
constexpr int kv_arg_id = 2;  ///< k plane | v plane
constexpr int o_arg_id = 0;   ///< [Q_CHUNK][DQ] bf16, same indexing
} // namespace

template <class Layout>
void gen_headpar_attn_seq(npu_sequence* seq, const Layout& t, int L_begin,
                          int L_valid, const rtp_addresses& rtp) {
    const int DH       = t.DH;                    // 256
    const int Heads    = t.DQ / t.DH;             // 24 q heads
    const int KV_Heads = t.num_kv_heads;          // 4

    if (Heads != 24 || KV_Heads != 4)
        throw std::runtime_error(
            "gen_headpar_attn_seq: the head partition is not 24 q / 4 kv");
    if (L_valid <= 0 || L_valid > 8)
        throw std::runtime_error(
            "gen_headpar_attn_seq: L_valid " + std::to_string(L_valid) +
            " is outside 1..8 -- this core serves the verify batch only");
    if (L_begin < 0)
        throw std::runtime_error("gen_headpar_attn_seq: L_begin is negative");

    const size_t kv_row  = (size_t)DH * KV_Heads;      // DK == DV
    const size_t v_plane = t.plane_rows() * kv_row;    // v_at(0)

    // The kernel's own count, from `pointer_block_q + Q_CHUNK`; keep the two in
    // step or the CTs will walk past the blocks the shims sent (or stall).
    const int kv_blocks = (L_begin + Q_CHUNK + KV_CHUNK - 1) / KV_CHUNK;
    if ((size_t)(kv_blocks * KV_CHUNK) > t.plane_rows())
        throw std::runtime_error(
            "gen_headpar_attn_seq: keys through " +
            std::to_string(kv_blocks * KV_CHUNK) + " exceed the plane's " +
            std::to_string(t.plane_rows()) + " rows");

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

    // Each compute column: o, then K and V. A two-head sub-pass writes two
    // heads; the CT rows above them are idle and write nothing.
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
            const size_t k_offset = (size_t)s.kvh * DH;
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), kv_arg_id, MM2S, shim,
                (npu_bd_id)sp, it_channel_0,
                {0, 0, 0, (uint32_t)k_offset},
                {1, (uint32_t)kv_blocks, (uint32_t)KV_CHUNK, (uint32_t)DH},
                {0, (uint32_t)(KV_CHUNK * kv_row), (uint32_t)kv_row, 1},
                -1, 0, false);
            seq->npu_dma_memcpy_nd(
                sizeof(bf16), kv_arg_id, MM2S, shim,
                (npu_bd_id)(2 + sp), it_channel_1,
                {0, 0, 0, (uint32_t)(v_plane + k_offset)},
                {1, (uint32_t)kv_blocks, (uint32_t)KV_CHUNK, (uint32_t)DH},
                {0, (uint32_t)(KV_CHUNK * kv_row), (uint32_t)kv_row, 1},
                -1, 0, false);
        }
    }

    for (int c = 0; c < COLS; c++) {
        const npu_tiles shim = get_tile(0, col_hw[c]);
        for (int sp = 0; sp < MAX_SUB && col_sub[c][sp].nheads > 0; sp++)
            seq->npu_dma_wait(shim, S2MM, it_channel_0);
    }

    seq->cmds2seq();
}

template void gen_headpar_attn_seq<attn_layout>(
    npu_sequence*, const attn_layout&, int, int, const rtp_addresses&);

} // namespace headpar_attn
} // namespace q38npu
