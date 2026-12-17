// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kernel/tq4_aie.h
/// \brief Qwen3.8 prefill adapter over the shared TQ4 AIE primitives.
///
/// The geometry-independent primitives (domain transform, LUT init, inverse
/// transform, unpack/scale) come from common/kernel/tq4_aie_common.h. The
/// prefill-only slot dequantisers stay here: the prefill streams 16-bit slots
/// whose K rms is 12-bit and whose V carries a 5-bit code + 11-bit rms folded
/// into the value, while the verify kernels use the packed plane / 4-bit slot
/// layout. See the common header for the geometry and partial-RoPE contract.
#ifndef __TQ4_AIE_H__
#define __TQ4_AIE_H__

#include <aie_api/aie.hpp>
#include <aie_api/operators.hpp>
#include <math.h>

#include "common.h"
#include <stdint.h>

#include "tq4_aie_common.h"

namespace tq4aie {

constexpr int DIM = 256;   ///< head_dim of the full-attention layers
/// 1/sqrt(DIM); a constant because AIE C++ has no libm sqrtf here.
constexpr float INV_SQRT_DIM = 0.0625f;

/// Qwen3.8 codec geometry: DH=256, KEYS=16, DB=8, L_TOKENS=8, 4-B rms slot.
using geom = flm::tq4::geometry<DIM, 16, 8, 8, 4>;
static_assert(geom::INV_SQRT == INV_SQRT_DIM, "INV_SQRT_DIM must match the geometry");

inline uint32_t lcg(uint32_t& s) { return flm::tq4::lcg(s); }

inline void wht(float* a, int n) { flm::tq4::wht(a, n); }

inline void apply_signs(float* a, int n, uint32_t seed) {
    flm::tq4::apply_signs(a, n, seed);
}

/// g = (signs, WHT, 1/sqrt(n)), the domain the centroids are stored in.
inline void to_domain(float* a, int n, uint32_t seed) {
    flm::tq4::to_domain(a, n, seed, INV_SQRT_DIM);
}

/// Lloyd-Max 4-bit codebook, N(0,1); constant per model.  Stored as bf16 bit
/// patterns because the LUT reads the table as bit patterns.
constexpr uint16_t CB4_BITS[16] = {
    0xC02F, 0xC004, 0xBFCF, 0xBFA1, 0xBF71, 0xBF28, 0xBEC7, 0xBE03,
    0x3E03, 0x3EC7, 0x3F28, 0x3F71, 0x3FA1, 0x3FCF, 0x4004, 0x402F,
};

/// 32-level Lloyd-Max codebook, N(0,1), for the 5-bit V slots.
constexpr uint16_t CB5_BITS[32] = {
    0xC04C, 0xC027, 0xC00E, 0xBFF7, 0xBFD8, 0xBFBD, 0xBFA5, 0xBF8F,
    0xBF76, 0xBF50, 0xBF2D, 0xBF0C, 0xBED6, 0xBE98, 0xBE35, 0xBD71,
    0x3D71, 0x3E35, 0x3E98, 0x3ED6, 0x3F0C, 0x3F2D, 0x3F50, 0x3F76,
    0x3F8F, 0x3FA5, 0x3FBD, 0x3FD8, 0x3FF7, 0x400E, 0x4027, 0x404C,
};

/// Slot layout: K `[12-bit rms_q][4-bit code]`, V `[11-bit rms_q][5-bit code]`,
/// rms = RMS_MIN + rms_q*step.  The real model's per-head K/V rms spans
/// ~0.28 .. 5.4 (K ~1.1-1.6), so both ranges are [0, 16]: K step 0.0039,
/// V step 0.0078.  The old [0.02, 0.8] range saturated every K vector and
/// large V vectors.
constexpr float RMS_MIN  = 0.0f;
constexpr float RMS_STEP = 16.0f / 4095.0f;
constexpr float RMS_STEP_V = 16.0f / 2047.0f;

/// Fill the two IRON LUT buffers with the codebook.
///
/// Each table holds one 32-byte run of 16 bf16 entries stored twice: the LUT
/// read takes address bit 5 from the lane parity, so the duplicate supplies
/// the other half of the four-way gather.  The two tables must sit in
/// different banks; the IRON side places them there (`mem_bank` 0 and 3).
inline void init_lut(uint16_t* ab, uint16_t* cd) {
    flm::tq4::init_lut(ab, cd, CB4_BITS);
}

/// Element-wise in-place dequant of `n` slots (n a multiple of 32).
///
/// One 16-entry LUT fetch handles 32 slots: the key is the 4-bit code and
/// `step_bits=0` addresses the 4-byte slot of that code (probed on npu2: keys
/// 0..15 return entries 0..15, keys 16..31 wrap into the duplicated run).
/// `step_bits=1` would return entry code>>1 and `2` entry code>>2.
///
/// Out of line on purpose: inlined into attn() the old select tree spilled
/// ~2 KB of vectors and overflowed this core's 3 KB stack.
__attribute__((noinline)) void dequant_slots(bf16* buf, int n,
                                             const uint16_t* ab,
                                             const uint16_t* cd) {
    constexpr int V = 32;
    using lut_t = aie::lut<4, bf16>;
    const lut_t lut(16, (const bf16*)ab, (const bf16*)cd);
    aie::parallel_lookup<uint16_t, lut_t, aie::lut_oor_policy::truncate>
        lookup(lut, /*step_bits=*/0);
    const aie::vector<float, V> vstep = aie::broadcast<float, V>(RMS_STEP);
    const aie::vector<float, V> vmin  = aie::broadcast<float, V>(RMS_MIN);

    const uint16_t* slots = (const uint16_t*)buf;
    for (int i = 0; i < n; i += V) {
        const aie::vector<uint16_t, V> s = aie::load_v<V>(slots + i);
        const aie::vector<uint16_t, V> code =
            aie::bit_and(s, aie::broadcast<uint16_t, V>((uint16_t)0xF));
        const aie::vector<bf16, V> cb = lookup.fetch(code);

        aie::accum<accfloat, V> cb_acc;
        cb_acc.from_vector(cb);
        const aie::vector<float, V> cb_f = cb_acc.to_vector<float>();

        const aie::vector<uint16_t, V> rmsq = aie::downshift(s, 4);
        const aie::vector<float, V> rms_f = aie::to_float(rmsq);
        const aie::vector<float, V> rms =
            aie::add(aie::mul(rms_f, vstep).to_vector<float>(), vmin);

        const aie::accum<accfloat, V> val = aie::mul(cb_f, rms);
        aie::store_v(buf + i, val.to_vector<bf16>());
    }
}

/// Fill the 32-entry V table pair.
///
/// aie2p stores each 16-entry run twice: the 128-byte array is
/// `[v0..v15][v0..v15][v16..v31][v16..v31]`.  Probed on npu2: keys 0..31
/// return entries 0..31 with `step_bits=0`.
inline void init_lut5(uint16_t* ab, uint16_t* cd) {
    for (int i = 0; i < 16; i++) {
        const uint16_t lo = CB5_BITS[i];
        const uint16_t hi = CB5_BITS[16 + i];
        ab[i] = ab[i + 16] = lo;
        ab[32 + i] = ab[48 + i] = hi;
        cd[i] = cd[i + 16] = lo;
        cd[32 + i] = cd[48 + i] = hi;
    }
}

/// Element-wise in-place dequant of the 5-bit V slots (n a multiple of 32).
///
/// The slot is `[11-bit rms][5-bit code]`; one 32-entry LUT fetch handles 32
/// slots, and the 32 codes index the whole table (no bit-4 select).
__attribute__((noinline)) void dequant_slots_v(bf16* buf, int n,
                                               const uint16_t* ab,
                                               const uint16_t* cd) {
    constexpr int V = 32;
    using lut_t = aie::lut<4, bf16>;
    const lut_t lut(32, (const bf16*)ab, (const bf16*)cd);
    aie::parallel_lookup<uint16_t, lut_t, aie::lut_oor_policy::truncate>
        lookup(lut, /*step_bits=*/0);
    const aie::vector<float, V> vstep = aie::broadcast<float, V>(RMS_STEP_V);

    const uint16_t* slots = (const uint16_t*)buf;
    for (int i = 0; i < n; i += V) {
        const aie::vector<uint16_t, V> s = aie::load_v<V>(slots + i);
        const aie::vector<uint16_t, V> code =
            aie::bit_and(s, aie::broadcast<uint16_t, V>((uint16_t)0x1F));
        const aie::vector<bf16, V> cb = lookup.fetch(code);

        aie::accum<accfloat, V> cb_acc;
        cb_acc.from_vector(cb);
        const aie::vector<float, V> cb_f = cb_acc.to_vector<float>();

        const aie::vector<uint16_t, V> rmsq = aie::downshift(s, 5);
        const aie::vector<float, V> rms =
            aie::mul(aie::to_float(rmsq), vstep).to_vector<float>();

        const aie::accum<accfloat, V> val = aie::mul(cb_f, rms);
        aie::store_v(buf + i, val.to_vector<bf16>());
    }
}

/// f = g^-1 = (WHT, 1/sqrt(n), signs).
__attribute__((noinline)) void from_domain(float* a, int n, uint32_t seed) {
    flm::tq4::wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= INV_SQRT_DIM;
    flm::tq4::apply_signs(a, n, seed);
}

/// Inverse transform for one logical row of the attention `y`/`o` buffer.
/// See FLM_TQ4_FROM_DOMAIN_ROWS in the common header: y is stored as 8x8
/// blocks and the butterflies are mapped through that layout.
inline void from_domain_rows(float* y, int rows, int n, uint32_t seed) {
    FLM_TQ4_FROM_DOMAIN_ROWS(y, rows, n, seed, INV_SQRT_DIM);
}

/// Packed indices -> centroids, still in the rotated domain.
inline void unpack(const uint8_t* packed, int n, const bf16* lut, float* out) {
    flm::tq4::unpack(packed, n, lut, out);
}

/// s[i][j] *= rms[j]: the per-key RMS the score needs in the rotated domain.
inline void scale_scores(float* s, int lq, int lk, const float* rms) {
    flm::tq4::scale_scores(s, lq, lk, rms);
}

} // namespace tq4aie

#endif // __TQ4_AIE_H__
