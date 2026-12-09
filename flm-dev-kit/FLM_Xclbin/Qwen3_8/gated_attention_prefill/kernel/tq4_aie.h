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

/// Lloyd-Max 4-bit codebook, N(0,1); constant per model.
constexpr float CB4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

/// Slot layout: `slot = [12-bit rms_q][4-bit code]`, rms = RMS_MIN + rms_q*step.
/// The real model's per-head K/V rms spans ~0.28 .. 5.4 (K ~1.1-1.6), so the
/// range is [0, 16]: step 0.0039, relative error <= 0.4% at rms 0.5.  The old
/// [0.02, 0.8] range saturated every K vector and large V vectors.
constexpr float RMS_MIN  = 0.0f;
constexpr float RMS_STEP = 16.0f / 4095.0f;

/// Element-wise in-place dequant of `n` slots (n a multiple of 32).
///
/// The scalar version (byte loads, uint16 decode, table index per element) was
/// the whole TQ4 overhead.  This handles 32 slots per iteration: one 512-bit
/// load, the four code bits as masks, the codebook entry via a 15-select tree
/// and rms via uint16 -> float + FMA.  Same arithmetic, same bf16 rounding.
///
/// Out of line on purpose: inlined into attn() the broadcast leaves spilled
/// ~2 KB of vectors, the frame reached 4160 B against this core's 3072 B stack
/// and the kernel hung.  Standalone the frames are 1984 B + 640 B.
__attribute__((noinline)) void dequant_slots(bf16* buf, int n) {
    constexpr int V = 32;
    const aie::vector<uint16_t, V> k1 = aie::broadcast<uint16_t, V>((uint16_t)0x1);
    const aie::vector<uint16_t, V> k2 = aie::broadcast<uint16_t, V>((uint16_t)0x2);
    const aie::vector<uint16_t, V> k4 = aie::broadcast<uint16_t, V>((uint16_t)0x4);
    const aie::vector<uint16_t, V> k8 = aie::broadcast<uint16_t, V>((uint16_t)0x8);
    const aie::vector<float, V> vstep = aie::broadcast<float, V>(RMS_STEP);
    const aie::vector<float, V> vmin  = aie::broadcast<float, V>(RMS_MIN);

    const uint16_t* slots = (const uint16_t*)buf;
    for (int i = 0; i < n; i += V) {
        const aie::vector<uint16_t, V> s = aie::load_v<V>(slots + i);
        const aie::vector<uint16_t, V> code =
            aie::bit_and(s, aie::broadcast<uint16_t, V>((uint16_t)0xF));
        const aie::vector<uint16_t, V> rmsq = aie::downshift(s, 4);

        const aie::mask<V> b0 = aie::eq(aie::bit_and(code, k1), k1);
        const aie::mask<V> b1 = aie::eq(aie::bit_and(code, k2), k2);
        const aie::mask<V> b2 = aie::eq(aie::bit_and(code, k4), k4);
        const aie::mask<V> b3 = aie::eq(aie::bit_and(code, k8), k8);

        // Nested so only a few broadcast leaves are live at once: Peano
        // otherwise keeps all 16 and spills ~1 KB of vectors to the stack,
        // which overflows this core's stack budget.
        auto bc = [](int z) {
            return aie::broadcast<bf16, V>((bf16)CB4[z]);
        };
        const aie::vector<bf16, V> r0 = aie::select(
            aie::select(aie::select(bc(0), bc(1), b0),
                        aie::select(bc(2), bc(3), b0), b1),
            aie::select(aie::select(bc(4), bc(5), b0),
                        aie::select(bc(6), bc(7), b0), b1), b2);
        const aie::vector<bf16, V> r1 = aie::select(
            aie::select(aie::select(bc(8), bc(9), b0),
                        aie::select(bc(10), bc(11), b0), b1),
            aie::select(aie::select(bc(12), bc(13), b0),
                        aie::select(bc(14), bc(15), b0), b1), b2);
        const aie::vector<bf16, V> cb = aie::select(r0, r1, b3);

        aie::accum<accfloat, V> cb_acc;
        cb_acc.from_vector(cb);
        const aie::vector<float, V> cb_f = cb_acc.to_vector<float>();

        const aie::vector<float, V> rms_f = aie::to_float(rmsq);
        const aie::vector<float, V> rms =
            aie::add(aie::mul(rms_f, vstep).to_vector<float>(), vmin);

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
