// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4.hpp
/// \brief The rotated-domain 4-bit TurboQuant arithmetic the attention kernel
///        will run: no WHT per key, only a LUT lookup.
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

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "typedef.hpp"

namespace qwen38::tq4 {

constexpr int DIM = 256;

/// FLM_TQ4_PLANE4=1: the KV plane is the true 4-bit one
/// (`verify/npu/tq4_plane4.hpp`, 1056 B/key) instead of the 16-bit slot plane
/// (`tq4_plane.hpp`, 4096 B/key).  The flag is independent of FLM_TQ4 so the
/// two engines can be built and swapped without rebuilding the host: it only
/// decides which *layout* the verify path and the sequence use.
///
/// It is a host-layout switch, not a bitstream switch: the xclbin it needs is
/// a separate plane4 build (`-DPLANE4_KV`, staged as
/// `attention_layer_plane4.xclbin`), and the engine refuses to run with this
/// flag unless FLM_TQ4=1, FLM_TQ4_VERIFY=1 and FLM_TQ4_PREFILL_BF16=1 --
/// see layer_stack::build and qwen3_8mtp_npu.cpp for why each is required.
/// Its RTP words are the locked constants in attn_rtp_addresses::plane4();
/// FLM_Q38_PLANE4_RTP overrides them for a local build and logs a warning.
/// FLM_PLANE4_DUMP=1: the verify bitstream is the debug build with the rope
/// tap (-DPLANE4_DUMP), which copies the pass buffer's codes+rms to the x BO
/// once per pass. The engine also loads attention_layer_planedump.xclbin.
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

inline uint32_t lcg(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

/// In-place fast Walsh-Hadamard transform, unnormalised. Same order as
/// `tq_sim::wht`.
inline void wht(float* a, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1)
            for (int j = 0; j < len; ++j) {
                const float u = a[i + j], v = a[i + j + len];
                a[i + j] = u + v;
                a[i + j + len] = u - v;
            }
}

inline void signs(float* a, int n, uint32_t seed) {
    uint32_t s = seed;
    for (int i = 0; i < n; ++i)
        if (lcg(s) & 0x80000000u) a[i] = -a[i];
}

/// g: signs, WHT, 1/sqrt(n). The domain the centroids are stored in.
inline void to_domain(float* a, int n, uint32_t seed) {
    signs(a, n, seed);
    wht(a, n);
    const float k = 1.0f / std::sqrt((float)n);
    for (int i = 0; i < n; ++i) a[i] *= k;
}

/// f: WHT, 1/sqrt(n), signs. The inverse of `to_domain`.
inline void from_domain(float* a, int n, uint32_t seed) {
    wht(a, n);
    const float k = 1.0f / std::sqrt((float)n);
    for (int i = 0; i < n; ++i) a[i] *= k;
    signs(a, n, seed);
}

/// Nearest centroid index for `x` in a sorted, symmetric codebook.
inline int nearest(const float* cb, int nc, float x) {
    int lo = 0, hi = nc - 1;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > cb[mid]) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && std::fabs(x - cb[lo - 1]) < std::fabs(x - cb[lo])) lo--;
    return lo;
}

/// Quantise one head vector into `bits`-bit indices in the rotated domain.
/// \param v     [n] the raw vector
/// \param out   [n/2] packed indices, 2 per byte, low nibble first
/// \return      the RMS the vector was normalised by (0 leaves `out` zeroed)
inline float pack(const float* v, int n, int bits, uint32_t seed,
                  const float* cb, uint8_t* out) {
    float tmp[DIM];
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) { tmp[i] = v[i]; ss += v[i] * v[i]; }
    const float rms = std::sqrt(ss / (float)n);
    const int nc = 1 << bits;
    const int mask = (1 << bits) - 1;
    for (int i = 0; i < n; i += 2) out[i >> 1] = 0;
    if (rms < 1e-8f) return 0.0f;

    const float inv = 1.0f / rms;
    for (int i = 0; i < n; ++i) tmp[i] *= inv;
    to_domain(tmp, n, seed);
    for (int i = 0; i < n; ++i) {
        const int idx = nearest(cb, nc, tmp[i]) & mask;
        out[i >> 1] |= (uint8_t)(idx << (4 * (i & 1)));
    }
    return rms;
}

/// One packed vector back to centroids, still in the rotated domain.
inline void unpack(const uint8_t* packed, int n, int bits, const float* cb, float* out) {
    const int mask = (1 << bits) - 1;
    for (int i = 0; i < n; ++i)
        out[i] = cb[(packed[i >> 1] >> (4 * (i & 1))) & mask];
}

/// Rotate a q row into the stored domain once.
inline void q_to_domain(const float* q, int n, uint32_t seed, float* out) {
    for (int i = 0; i < n; ++i) out[i] = q[i];
    to_domain(out, n, seed);
}

/// `y = f(sum_i p_i * rms_i * c_i)`: the AV result back out of the domain.
inline void y_from_domain(float* y, int n, uint32_t seed) {
    from_domain(y, n, seed);
}

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_HPP__
