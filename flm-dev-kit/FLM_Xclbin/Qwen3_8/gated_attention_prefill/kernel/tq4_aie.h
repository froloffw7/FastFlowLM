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
inline void from_domain(float* a, int n, uint32_t seed) {
    wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= INV_SQRT_DIM;
    apply_signs(a, n, seed);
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
