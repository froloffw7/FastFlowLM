// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4.hpp
/// \brief The rotated-domain 4-bit TurboQuant arithmetic the attention kernel
///        will run: no WHT per key, only a LUT lookup.
///
/// The model-independent arithmetic lives in `tq4/tq4.hpp`; this header is the
/// Qwen3.8 adapter: it fixes the default head dimension to 256 and owns the
/// Qwen3.8-specific `FLM_TQ4*` environment flags and xclbin/RTP selection.
///
/// `tq_sim.hpp` (4.11) normalises a K/V head vector by its RMS, rotates it with
/// `g = W D / sqrt(n)`, quantises each coordinate to a Lloyd-Max centroid and
/// stores the *inverse*-rotated vector as bf16. A kernel that did the same
/// would pay a WHT per key or a dequant-then-rotate per key.
///
/// Instead store the **rotated** centroid vector `c` and the RMS. For an
/// orthogonal transform, `q . k = g(q) . g(k)`, so:
///
///   q_rot = g(q)                     once per q row
///   score = (q_rot . c_k) * rms_k    LUT lookups only, no WHT
///   y_rot = sum_i p_i * rms_v_i * c_v_i
///   y     = f(y_rot)                 once per q row, f = D W / sqrt(n) = g^-1
///
/// The two rotations are g = (signs, WHT, 1/sqrt(n)) and f = (WHT, 1/sqrt(n),
/// signs); f(g(x)) = x. `tq_sim`'s forward is g and its inverse is f.
///
/// This header is the scalar reference the AIE kernel must reproduce.
#ifndef __QWEN3_8MTP_NPU_TQ4_HPP__
#define __QWEN3_8MTP_NPU_TQ4_HPP__

#include <cstdint>
#include <cstdlib>

#include "typedef.hpp"
#include "tq4/tq4.hpp"

namespace qwen38::tq4 {

/// Qwen3.8 attention head dimension.
inline constexpr int DIM = 256;

// Model-independent arithmetic from the shared TQ4 layer.
using ::flm::tq4::SEED;
using ::flm::tq4::CB;
using ::flm::tq4::CODEBOOK;
using ::flm::tq4::MAX_DIM;
// (`RMS_STEP` stays qualified as `::flm::tq4::RMS_STEP` / `PLANE4_RMS_STEP`:
//  legacy V4 has its own 12-bit `qwen38::tq4::RMS_STEP` in tq4_plane.hpp.)
// 16-bit RMS quantiser (the legacy V4 12-bit `rms_to_q`/`q_to_rms` stay in
// `tq4_plane.hpp` and must not be shadowed by the shared short names).
using ::flm::tq4::rms_to_q16;
using ::flm::tq4::q16_to_rms;
using ::flm::tq4::load_rms16;
using ::flm::tq4::store_rms16;
using ::flm::tq4::bf16_bits_to_float;
using ::flm::tq4::float_to_bf16_bits;
using ::flm::tq4::lcg;
using ::flm::tq4::wht;
using ::flm::tq4::signs;
using ::flm::tq4::to_domain;
using ::flm::tq4::from_domain;
using ::flm::tq4::nearest;
using ::flm::tq4::pack;
using ::flm::tq4::unpack;
using ::flm::tq4::q_to_domain;
using ::flm::tq4::y_from_domain;
using ::flm::tq4::kv_layer_idx;
using ::flm::tq4::kv_layer_idx_of;

/// FLM_TQ4_PLANE4=1: the KV plane is the true 4-bit one
/// (`verify/npu/tq4_plane4.hpp`, 1056 B/key) instead of the 16-bit slot plane
/// (`tq4_plane.hpp`, 4096 B/key).  It selects both the layout the verify path
/// and the sequence use, and implies FLM_TQ4=1, FLM_TQ4_VERIFY=1 and
/// FLM_TQ4_PREFILL_BF16=1 whenever those flags are unset or empty (see
/// `tq4_plane.hpp`).  Explicitly setting any of them to a false value
/// (leading '0') is a conflict rejected by qwen3_8mtp_npu.cpp::_init_device().
///
/// It is a host-layout switch, not a bitstream switch: the xclbin it needs is
/// a separate plane4 build (`-DPLANE4_KV`, staged as
/// `attention_layer_plane4.xclbin`), and those three flags are required because
/// the 4-bit plane is produced by the host after a bf16 prefill and read by its
/// own verify build -- see layer_stack::build, qwen3_8mtp_npu.cpp and
/// TQ4_4BIT_PLAN.md §5 for why each is required.
/// Its RTP words are the locked constants in attn_rtp_addresses::plane4();
/// FLM_Q38_PLANE4_RTP overrides them for a local build and logs a warning.
/// FLM_PLANE4_DUMP=1: the verify bitstream is the debug build with the rope
/// tap (-DPLANE4_DUMP), which copies the pass buffer's codes+rms to the x BO
/// once per pass. The engine also loads attention_layer_planedump.xclbin.
/// FLM_PLANE4_DUMP=1 does not imply the flags above by itself: it still needs
/// FLM_TQ4_PLANE4=1, which supplies them.
inline bool plane4_dump() {
    static const bool on = [] {
        const char* e = std::getenv("FLM_PLANE4_DUMP");
        return e && e[0] && e[0] != '0';
    }();
    return on;
}

inline bool plane4() {
    static const bool on = [] {
        const char* e = std::getenv("FLM_TQ4_PLANE4");
        return e && e[0] && e[0] != '0';
    }();
    return on;
}

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_HPP__
