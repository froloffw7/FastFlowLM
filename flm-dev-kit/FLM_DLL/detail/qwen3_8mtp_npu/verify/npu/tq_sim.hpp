// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file verify/npu/tq_sim.hpp
/// \brief Host-side TurboQuant KV simulation: WHT rotation + Lloyd-Max scalar
///        quantization, then the inverse, written back as bf16.
///
/// This is a *quality* probe, not a kernel. The AIE attention path still reads
/// the same bf16 cache; the host quantizes each K/V head vector in place after
/// it is appended, so the model sees the reconstruction error a 3/4-bit cache
/// would introduce. It is the MSE variant of TurboQuant (arXiv 2504.19874):
/// no QJL residual, so the inner-product error is slightly pessimistic. If a
/// bit width survives here, the real kernel has at least as much headroom.
///
/// \note Off unless FLM_TQ_SIM_BITS=3 or 4. Values are per 128-wide head
///       vector, RMS-normalised, sign-flipped, WHT-rotated, nearest-centroid
///       quantized, inverse-rotated and scaled back.
#ifndef __QWEN3_8MTP_NPU_TQ_SIM_HPP__
#define __QWEN3_8MTP_NPU_TQ_SIM_HPP__

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "typedef.hpp"

namespace qwen38::tq_sim {

/// TurboQuant operates per head vector. Qwen3.8's full attention uses 256;
/// the transform is a power-of-two WHT, so 128 also fits.
constexpr int MAX_DIM = 256;

/// Lloyd-Max centroids for N(0,1), from the TurboQuant reference / MNN's
/// implementation. Symmetric, sorted ascending.
inline const float* codebook(int bits) {
    static const float tq3[8] = {
        -2.1519f, -1.3439f, -0.7560f, -0.2451f,
         0.2451f,  0.7560f,  1.3439f,  2.1519f,
    };
    static const float tq4[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f, -0.388671875f, -0.1279296875f,
     0.1279296875f, 0.388671875f, 0.65625f, 0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
    };
    return bits == 4 ? tq4 : (bits == 3 ? tq3 : nullptr);
}

inline int env_bits() {
    const char* e = std::getenv("FLM_TQ_SIM_BITS");
    if (!e || !e[0]) return 0;
    const int b = std::atoi(e);
    return (b == 3 || b == 4) ? b : 0;
}

/// In-place fast Walsh-Hadamard transform, unnormalised.
inline void wht(float* a, int n) {
    for (int len = 1; len < n; len <<= 1) {
        for (int i = 0; i < n; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j];
                const float v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
        }
    }
}

inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

/// Quantize one head vector in place. `seed` picks the random-sign rotation;
/// it is fixed per (layer, head, plane), as the paper's rotation is fixed.
inline void quantize_vector(bf16* v, int n, int bits, uint32_t seed) {
    const float* cb = codebook(bits);
    if (!cb || n <= 0 || n > MAX_DIM || (n & (n - 1))) return;

    float x[MAX_DIM];
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) {
        x[i] = static_cast<float>(v[i]);
        ss += x[i] * x[i];
    }
    const float rms = std::sqrt(ss / static_cast<float>(n));
    if (rms < 1e-8f) return;
    const float inv_rms = 1.0f / rms;
    for (int i = 0; i < n; ++i) x[i] *= inv_rms;

    // A random sign flip followed by WHT is a data-oblivious rotation.
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) x[i] = -x[i];

    wht(x, n);
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt;

    // Nearest Lloyd-Max centroid. The codebook is symmetric and sorted; a
    // binary search is four comparisons at 4 bits, three at 3.
    const int nc = 1 << bits;
    for (int i = 0; i < n; ++i) {
        int lo = 0, hi = nc - 1;
        while (lo < hi) {
            const int mid = (lo + hi) >> 1;
            if (x[i] > cb[mid]) lo = mid + 1; else hi = mid;
        }
        if (lo > 0 && std::fabs(x[i] - cb[lo - 1]) < std::fabs(x[i] - cb[lo]))
            lo--;
        x[i] = cb[lo];
    }

    // Inverse rotation: O is symmetric and O^2 = I, so O then the signs.
    wht(x, n);
    for (int i = 0; i < n; ++i) x[i] *= inv_sqrt;
    s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) x[i] = -x[i];
    for (int i = 0; i < n; ++i) v[i] = bf16(x[i] * rms);
}

} // namespace qwen38::tq_sim

#endif // __QWEN3_8MTP_NPU_TQ_SIM_HPP__
