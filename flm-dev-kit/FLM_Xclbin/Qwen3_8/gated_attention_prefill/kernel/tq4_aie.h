// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kernel/tq4_aie.h
/// \brief 4-bit TurboQuant primitives for the prefill attention kernel.
///
/// The scalar twin of `verify/npu/tq4.hpp` (gated there against `tq_sim`):
/// dequantise a packed key with a 16-entry codebook, rotate a q row into the
/// stored domain, and scale the score columns by the per-key RMS. No WHT runs
/// per key; the two WHTs are per q row.
///
/// Scalar first: correctness before the LUT16/vector version. `aie::lut` +
/// `aie::parallel_lookup` (AIE2 LUT16) is the intended fast path for
/// `unpack()`.
#ifndef __TQ4_AIE_H__
#define __TQ4_AIE_H__

#include <aie_api/aie.hpp>
#include <aie_api/operators.hpp>
#include <math.h>

#include "common.h"
#include <stdint.h>

namespace tq4aie {

constexpr int DIM = 256;   ///< head_dim of the full-attention layers
/// 1/sqrt(DIM); a constant because AIE C++ has no libm sqrtf here.
constexpr float INV_SQRT_DIM = 0.0625f;

inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

inline void wht(float* a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

inline void apply_signs(float* a, int n, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) a[i] = -a[i];
}

/// g = (signs, WHT, 1/sqrt(n)), the domain the centroids are stored in.
inline void to_domain(float* a, int n, uint32_t seed) {
    apply_signs(a, n, seed);
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= INV_SQRT_DIM;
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
    for (int i = 0; i < 16; i++) {
        ab[i] = ab[i + 16] = CB4_BITS[i];
        cd[i] = cd[i + 16] = CB4_BITS[i];
    }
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
///
/// Standalone reference; the kernel's row-wise inverse is from_domain_rows()
/// below, which maps the transform through the blocked y/o layout instead of
/// assuming contiguous 256-float rows.
__attribute__((noinline)) void from_domain(float* a, int n, uint32_t seed) {
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= INV_SQRT_DIM;
    apply_signs(a, n, seed);
}

/// Inverse transform for one logical row of the attention `y`/`o` buffer.
///
/// `y` is NOT plain [row][dim]: the kernel's o path stores it as 8x8 blocks,
/// `y[o_col*64 + r*8 + c]` being row `r`, dimension `o_col*8 + c` (that is what
/// `scale_div_aie` consumes: eight rows of eight dimensions, with l[0..7]).
/// A contiguous 256-float WHT would therefore mix eight different query rows,
/// so the butterflies are mapped through the layout:
///   - len 1/2/4 stay inside one 8-dim block (contiguous),
///   - len 8..128 pair blocks, which are 64 floats apart.
/// The scale and the sign pattern are still applied in natural dimension order.
inline void from_domain_rows(float* y, int rows, int n, uint32_t seed) {
    for (int r = 0; r < rows; ++r) {
        float* base = y + (r >> 3) * 8 * n + (r & 7) * 8;

        // len = 1, 2, 4: an 8-point WHT inside every dimension block.
        for (int q = 0; q < n / 8; ++q) {
            float* a = base + q * 64;
            for (int len = 1; len < 8; len <<= 1)
                for (int i = 0; i < 8; i += len << 1)
                    for (int j = 0; j < len; ++j) {
                        const float u = a[i + j], v = a[i + j + len];
                        a[i + j] = u + v;
                        a[i + j + len] = u - v;
                    }
        }

        // len = 8 .. n/2: butterflies across dimension blocks (64 floats/block).
        for (int len = 8; len < n; len <<= 1) {
            const int blk = len >> 3;
            for (int q = 0; q < n / 8; q += blk << 1)
                for (int j = 0; j < blk; ++j) {
                    float* a = base + (q + j) * 64;
                    float* b = base + (q + j + blk) * 64;
                    for (int c = 0; c < 8; ++c) {
                        const float u = a[c], v = b[c];
                        a[c] = u + v;
                        b[c] = u - v;
                    }
                }
        }

        for (int d = 0; d < n; ++d)
            base[(d >> 3) * 64 + (d & 7)] *= INV_SQRT_DIM;
        uint32_t s = seed;
        for (int d = 0; d < n; ++d)
            if (lcg(s) & 0x80000000u) {
                float* p = base + (d >> 3) * 64 + (d & 7);
                *p = -*p;
            }
    }
}

/// Packed indices -> centroids, still in the rotated domain.
inline void unpack(const uint8_t* packed, int n, const bf16* lut, float* out) {
    for (int i = 0; i < n; ++i)
        out[i] = (float)lut[(packed[i >> 1] >> (4 * (i & 1))) & 0xF];
}

/// s[i][j] *= rms[j]: the per-key RMS the score needs in the rotated domain.
inline void scale_scores(float* s, int lq, int lk, const float* rms) {
    for (int i = 0; i < lq; ++i)
        for (int j = 0; j < lk; ++j)
            s[i * lk + j] *= rms[j];
}

} // namespace tq4aie

#endif // __TQ4_AIE_H__
