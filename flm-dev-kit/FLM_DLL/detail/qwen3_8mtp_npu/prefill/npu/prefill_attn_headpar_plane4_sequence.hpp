// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file prefill/npu/prefill_attn_headpar_plane4_sequence.hpp
/// \brief Instruction sequence for the head-parallel plane4 prefill core.
///
/// Same 24-q-head / 4-kv-head floorplan and query layout as the bf16
/// head-parallel core, but the KV cache is read directly from the 4-bit plane4
/// layout (`MAX_L * 1056 B`): each 16-key group holds one 4224-B chunk per
/// plane4 column (4096 B codes + 128 B RMS), and every 4224-B chunk is read as
/// two 2112-B runs with an 8448-B group stride. The host rotates Q into the
/// TQ4 codebook domain before the dispatch; the kernel rotates the output back.
///
/// Descriptor layout mirrors `gated_attention_prefill_headpar_plane4/host/
/// headpar_plane4_test.cpp`. Hardware changes here are not a public API; they
/// must be mirrored in `kernel/attn.cc` and `iron/attn_aie.py`, and the RTP
/// addresses re-read from `attn.mlir.prj/input_with_addresses.mlir`.
#ifndef __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_PLANE4_SEQUENCE_HPP__
#define __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_PLANE4_SEQUENCE_HPP__

#include "verify/npu/attn_weights.hpp"      // q38npu::attn_layout

#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

#include <cstdint>

namespace q38npu {

namespace headpar_plane4_attn {

/// Query rows per (and only) round. The verify batch is at most 8, padded.
constexpr int Q_CHUNK = 64;
/// Keys per KV block. Independent of the query chunk.
constexpr int KV_CHUNK = 128;
/// Compute columns and CT rows.
constexpr int COLS = 6;
constexpr int CT_ROWS = 4;
/// Sub-passes per compute column: columns 1 and 5 carry two KV heads.
constexpr int MAX_SUB = 2;

/// One KV-head pass over a column's heads.
struct sub_pass {
    int head0;    ///< first q head of the four-head block
    int nheads;   ///< real heads in this sub-pass (4, or 2)
    int kvh;      ///< the KV head this sub-pass walks
};

/// The floorplan, in one place. Hardware columns 0,1,2,4,5,6.
constexpr int col_hw[COLS] = {0, 1, 2, 4, 5, 6};
constexpr sub_pass col_sub[COLS][MAX_SUB] = {
    {{0, 4, 0}, {-1, 0, -1}},
    {{4, 2, 0}, {6, 2, 1}},
    {{8, 4, 1}, {-1, 0, -1}},
    {{12, 4, 2}, {-1, 0, -1}},
    {{16, 2, 2}, {18, 2, 3}},
    {{20, 4, 3}, {-1, 0, -1}},
};

/// Per-build core RTP addresses, read out of
/// `build/headpar_plane4/xclbins/rtp_addresses.txt`. These are the same words
/// as the bf16 headpar build; the plane4 kernel kept its layout.
struct rtp_addresses {
    uint32_t l_begin     = 57600;
    uint32_t l_chunks    = 11392;
    uint32_t window_size = 43136;
    uint32_t l_valid     = 57632;
};

/// Emit the whole window into `seq`. Must be re-emitted whenever `L_begin` or
/// `L_valid` changes. `L_valid` is 1..8; the caller pads q to Q_CHUNK rows.
template <class Layout>
void gen_headpar_plane4_attn_seq(npu_sequence* seq, const Layout& t,
                                 int L_begin, int L_valid,
                                 const rtp_addresses& rtp);

} // namespace headpar_plane4_attn
} // namespace q38npu

#endif  // __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_PLANE4_SEQUENCE_HPP__
