// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file prefill/npu/prefill_attn_headpar_sequence.hpp
/// \brief Instruction sequence for the head-parallel prefill core.
///
/// A second bitstream for the same eight-row verify batch as the lq=8 core.
/// Instead of splitting the keys, it splits the **24 q heads** across the 24
/// computing CTs: each CT runs the lq=8 block loop verbatim for one head over
/// the whole context, so every head's o is the single-walk arithmetic and
/// nothing is combined.
///
/// Six compute columns (0,1,2,4,5,6) x four CT rows. Columns 3 and 7 are q
/// hubs: a hub shim receives one 16 KiB block (four heads x eight rows) per
/// (column, sub-pass) and its memtile fans the block out to that column's four
/// CTs. A column whose KV head owns only two of its heads runs two sub-passes;
/// its other two rows drain the broadcast and write no o.
///
///     c0 [0-3]   kv0            c3 [12-15] kv2
///     c1 [4,5]   kv0            c4 [16,17] kv2
///        [6,7]   kv1               [18,19] kv3
///     c2 [8-11]  kv1            c5 [20-23] kv3
///
/// Hardware changes here are not a public API; they must be mirrored in
/// `attn.cc` and `iron/attn_aie.py`, and the RTP addresses re-read from
/// `attn.mlir.prj/input_with_addresses.mlir`.
#ifndef __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_SEQUENCE_HPP__
#define __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_SEQUENCE_HPP__

#include "verify/npu/attn_weights.hpp"      // q38npu::attn_layout

#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

#include <cstdint>

namespace q38npu {

namespace headpar_attn {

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
/// `build/.../attn.mlir.prj/input_with_addresses.mlir`. A stale value does not
/// fault; it writes some other buffer and the dispatch hangs in wait().
struct rtp_addresses {
    uint32_t l_begin     = 57600;
    uint32_t l_chunks    = 11392;
    uint32_t window_size = 43136;
    uint32_t l_valid     = 57632;
};

/// Emit the whole window into `seq`. Must be re-emitted whenever `L_begin` or
/// `L_valid` changes. `L_valid` is 1..8; the caller pads q to Q_CHUNK rows.
template <class Layout>
void gen_headpar_attn_seq(npu_sequence* seq, const Layout& t, int L_begin,
                          int L_valid, const rtp_addresses& rtp);

} // namespace headpar_attn
} // namespace q38npu

#endif  // __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_SEQUENCE_HPP__
