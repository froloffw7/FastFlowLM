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

/// f = g^-1 = (WHT, 1/sqrt(n), signs).
///
/// Kept out of line on purpose: Peano miscompiles this butterfly when it is
/// inlined inside a loop over rows (the inlined copy produces a wrong vector
/// although the identical standalone call is correct), and fully unrolling
/// 16 copies also blows up the core's code size (60 s timeout).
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
