// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4_plane.hpp
/// \brief Packed 4-bit KV plane in the bf16 plane shape the attention relay
/// already understands.
///
/// The memtile S2MM in this toolchain only delivers the base bf16-shaped plane
/// (128 keys x 256 bf16 = 512 B per key), so a TQ4 key is stored in exactly
/// that shape: one 16-bit slot per dimension,
///
///   slot = [12-bit quantised RMS][4-bit code]
///
/// The kernel then dequantises element-wise in place at the same address, and
/// the base `_attn_qk` / `_attn_fv` see the usual layout unchanged.
#ifndef __QWEN3_8MTP_NPU_TQ4_PLANE_HPP__
#define __QWEN3_8MTP_NPU_TQ4_PLANE_HPP__

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "typedef.hpp"
#include "verify/npu/tq4.hpp"

namespace qwen38::tq4 {

/// Read a FLM_* boolean flag: empty/unset falls back to `unset_value`, an
/// explicit value starting with '0' is false, any other non-empty value true.
inline bool env_flag(const char* name, bool unset_value = false) {
    const char* e = std::getenv(name);
    if (!e || !e[0]) return unset_value;
    return e[0] != '0';
}

/// True when `name` is explicitly set to a false value (non-empty, leading '0').
inline bool env_flag_explicit_false(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '0';
}

/// FLM_TQ4=1: the loaded attention_prefill.xclbin is the TQ4 build. The engine
/// then packs K/V on write, rotates q before the dispatch, and repacks the
/// cache to bf16 before any kernel that reads bf16 (verify/decode).
/// FLM_TQ4_PLANE4=1 implies this flag when FLM_TQ4 is unset/empty; explicitly
/// setting FLM_TQ4 to a false value is rejected in _init_device().
inline bool enabled() {
    static const bool on = env_flag("FLM_TQ4", plane4());
    return on;
}

/// FLM_TQ4_PREFILL_BF16=1: run the prefill attention on the base bf16 core
/// while still writing the TQ4 cache. The cache is packed once, lazily, before
/// the first verify dispatch -- so prefill pays no per-tile dequant and its
/// hidden states (the DFlash2 taps) are bit-identical to the base model.
/// FLM_TQ4_PLANE4=1 implies this flag when FLM_TQ4_PREFILL_BF16 is unset/empty;
/// explicitly setting it to a false value is rejected in _init_device().
inline bool prefill_bf16() {
    static const bool on = env_flag("FLM_TQ4_PREFILL_BF16", plane4());
    return on;
}

/// FLM_TQ4_VERIFY=1: the attention_layer.xclbin is also the TQ4 build (both
/// planes 4-bit), so the verify/decode path reads slots and the cache stays
/// packed.  Without it the packed cache is repacked to bf16 before verify.
/// FLM_TQ4_PLANE4=1 implies this flag when FLM_TQ4_VERIFY is unset/empty;
/// explicitly setting it to a false value is rejected in _init_device().
inline bool verify_tq4() {
    static const bool on = env_flag("FLM_TQ4_VERIFY", plane4());
    return on;
}

constexpr int ROW_BYTES = 512;   ///< 256 slots x 2 B, the bf16 row width
// The real model's per-head K/V rms spans ~0.28 .. 5.4 (K ~1.1-1.6), so the
// 12-bit field covers [0, 16]: step 0.0039, relative error <= 0.4% at rms 0.5.
// The old [0.02, 0.8] range saturated every K vector and large V vectors.
constexpr float RMS_MIN  = 0.0f;
constexpr float RMS_STEP = 16.0f / 4095.0f;

inline uint16_t rms_to_q(float rms) {
    int q = (int)std::lround((rms - RMS_MIN) / RMS_STEP);
    q = q < 0 ? 0 : (q > 4095 ? 4095 : q);
    return (uint16_t)q;
}

inline float q_to_rms(uint16_t q) { return RMS_MIN + (float)q * RMS_STEP; }

/// Pack one vector into `row` (ROW_BYTES) and return its RMS.
inline float pack_row(const float* v, uint32_t seed, const float* cb, uint8_t* row) {
    uint8_t packed[DIM / 2];
    const float rms = pack(v, DIM, 4, seed, cb, packed);
    const uint16_t rq = rms_to_q(rms);
    for (int c = 0; c < DIM; c++) {
        const uint16_t code = (uint16_t)((packed[c >> 1] >> (4 * (c & 1))) & 0xF);
        const uint16_t slot = (uint16_t)((rq << 4) | code);
        std::memcpy(row + (size_t)c * 2, &slot, 2);
    }
    return rms;
}

/// RMS stored in the first slot's header (all slots carry the same header).
inline float row_rms(const uint8_t* row) {
    uint16_t s;
    std::memcpy(&s, row, sizeof(s));
    return q_to_rms((uint16_t)(s >> 4));
}

/// One packed row back to centroids (rotated domain), plus its RMS.
inline void unpack_row(const uint8_t* row, const float* cb, float* out, float* rms) {
    for (int c = 0; c < DIM; c++) {
        uint16_t s;
        std::memcpy(&s, row + (size_t)c * 2, 2);
        out[c] = cb[s & 0xF];
    }
    if (rms) *rms = row_rms(row);
}

/// Pack one V vector: same format as K, 4-bit codes and a 12-bit rms.
/// (M0: V used to carry a 5-bit code and an 11-bit rms; the target 4-bit
/// plane has one rms width for both planes.)
inline float pack_row_v(const float* v, uint32_t seed, const float* cb,
                        uint8_t* row) {
    uint8_t packed[DIM / 2];
    const float rms = pack(v, DIM, 4, seed, cb, packed);
    const uint16_t rq = rms_to_q(rms);
    for (int c = 0; c < DIM; c++) {
        const uint16_t code = (uint16_t)((packed[c >> 1] >> (4 * (c & 1))) & 0xF);
        const uint16_t slot = (uint16_t)((rq << 4) | code);
        std::memcpy(row + (size_t)c * 2, &slot, 2);
    }
    return rms;
}

/// RMS stored in the first V slot's 12-bit header.
inline float row_rms_v(const uint8_t* row) { return row_rms(row); }

/// One packed V row back to centroids (rotated domain), plus its RMS.
inline void unpack_row_v(const uint8_t* row, const float* cb, float* out,
                         float* rms) {
    unpack_row(row, cb, out, rms);
}

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_PLANE_HPP__
