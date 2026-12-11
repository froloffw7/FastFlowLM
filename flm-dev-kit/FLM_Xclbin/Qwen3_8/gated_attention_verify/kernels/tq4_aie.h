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

#include "flm_rsqrt.h"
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

/// 32-level Lloyd-Max codebook for the 5-bit V slots.
constexpr float CB5[32] = {
    -3.1832f, -2.6029f, -2.2229f, -1.9298f, -1.6865f, -1.4758f, -1.2882f, -1.1178f,
    -0.9609f, -0.8144f, -0.6764f, -0.5450f, -0.4187f, -0.2964f, -0.1768f, -0.0587f,
     0.0587f,  0.1768f,  0.2964f,  0.4187f,  0.5450f,  0.6764f,  0.8144f,  0.9609f,
     1.1178f,  1.2882f,  1.4758f,  1.6865f,  1.9298f,  2.2229f,  2.6029f,  3.1832f,
};

/// Slot layout: `slot = [12-bit rms_q][4-bit code]`, rms = RMS_MIN + rms_q*step.
/// The real model's per-head K/V rms spans ~0.28 .. 5.4 (K ~1.1-1.6), so the
/// range is [0, 16]: step 0.0039, relative error <= 0.4% at rms 0.5.  The old
/// [0.02, 0.8] range saturated every K vector and large V vectors.
constexpr float RMS_MIN  = 0.0f;
constexpr float RMS_STEP = 16.0f / 4095.0f;

/// CB4 as bf16 bit patterns, in code order.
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
constexpr float RMS_STEP_V = 16.0f / 2047.0f;

/// Fill the 16-entry K table pair: [v0..v15][v0..v15].
inline void init_lut(uint16_t* ab, uint16_t* cd) {
    for (int i = 0; i < 16; i++) {
        ab[i] = ab[i + 16] = CB4_BITS[i];
        cd[i] = cd[i + 16] = CB4_BITS[i];
    }
}

/// Fill the 32-entry V table pair: [v0..v15][v0..v15][v16..v31][v16..v31].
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

/// 4-bit K dequant via the 16-entry LUT (same mapping as the prefill core).
__attribute__((noinline)) void dequant_slots_lut(bf16* buf, int n,
                                                 const uint16_t* ab,
                                                 const uint16_t* cd) {
    constexpr int V = 32;
    using lut_t = aie::lut<4, bf16>;
    const lut_t lut(16, (const bf16*)ab, (const bf16*)cd);
    aie::parallel_lookup<uint16_t, lut_t, aie::lut_oor_policy::truncate>
        lookup(lut, /*step_bits=*/0);
    const uint16_t* slots = (const uint16_t*)buf;
    for (int i = 0; i < n; i += V) {
        const aie::vector<uint16_t, V> s = aie::load_v<V>(slots + i);
        const aie::vector<uint16_t, V> code =
            aie::bit_and(s, aie::broadcast<uint16_t, V>((uint16_t)0xF));
        // Codebook only: the qk core applies the key's rms to its scores,
        // one multiply per key instead of one per dimension.
        aie::store_v(buf + i, lookup.fetch(code));
    }
}

/// The 16 key RMS values of a packed tile.
///
/// The plane is laid out as [dim block 8][16 keys][8 dims], and every slot of
/// a key carries the same [rms|code] header, so the first slot of each key's
/// 8-dim group is enough.  Returns the scale for that key's scores (K) or
/// probabilities (V); RMS_MIN is 0 for both formats.
inline aie::vector<bf16, 16> slot_rms16(const bf16* buf, int shift, float step) {
    const uint16_t* slots = (const uint16_t*)buf;
    float f[16];
    for (int j = 0; j < 16; j++)
        f[j] = (float)(slots[j * 8] >> shift) * step;
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::load_v<16>(f));
    return acc.to_vector<bf16>();
}

/// 5-bit V dequant via the 32-entry LUT.
__attribute__((noinline)) void dequant_slots_v(bf16* buf, int n,
                                               const uint16_t* ab,
                                               const uint16_t* cd) {
    constexpr int V = 32;
    using lut_t = aie::lut<4, bf16>;
    const lut_t lut(32, (const bf16*)ab, (const bf16*)cd);
    aie::parallel_lookup<uint16_t, lut_t, aie::lut_oor_policy::truncate>
        lookup(lut, /*step_bits=*/0);
    const uint16_t* slots = (const uint16_t*)buf;
    for (int i = 0; i < n; i += V) {
        const aie::vector<uint16_t, V> s = aie::load_v<V>(slots + i);
        const aie::vector<uint16_t, V> code =
            aie::bit_and(s, aie::broadcast<uint16_t, V>((uint16_t)0x1F));
        // Codebook only: the kv core applies the key's rms to its
        // probabilities before the P*V mmul.
        aie::store_v(buf + i, lookup.fetch(code));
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


/// bf16 in-place 256-point WHT (one rounding per stage, like a bf16 add).
/// Used by the decode/verify rope kernel, which has a 1 KB stack: a float
/// scratch would not fit, and the 4-bit quantization noise dominates the
/// ~1% rotation rounding anyway.
inline void wht_bf16(bf16* a, int n) {
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += len << 1)
            for (int j = 0; j < len; ++j) {
                const float u = (float)a[i + j], v = (float)a[i + j + len];
                a[i + j] = (bf16)(u + v);
                a[i + j + len] = (bf16)(u - v);
            }
}

/// to_domain in bf16: signs, WHT, 1/sqrt(n).
inline void rotate_row_bf16(bf16* a) {
    uint32_t s = 0x1234u;
    for (int i = 0; i < DIM; ++i)
        if (lcg(s) & 0x80000000u) a[i] = (bf16)(-(float)a[i]);
    wht_bf16(a, DIM);
    for (int i = 0; i < DIM; ++i)
        a[i] = (bf16)((float)a[i] * INV_SQRT_DIM);
}

inline uint16_t rms_to_q(float rms) {
    int q = (int)(rms / RMS_STEP + 0.5f);
    q = q < 0 ? 0 : (q > 4095 ? 4095 : q);
    return (uint16_t)q;
}

inline int nearest_code(float x) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > CB4[mid]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/// Pack one 256-dim bf16 row in place: rms header + 4-bit codes in the rotated
/// domain, exactly the layout `dequant_slots_lut` reads back.
inline void pack_row_bf16(bf16* row) {
    float ss = 0.0f;
    for (int c = 0; c < DIM; ++c) {
        const float v = (float)row[c];
        ss += v * v;
    }
    const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)DIM)) : 0.0f;
    rotate_row_bf16(row);
    const uint16_t rq = rms_to_q(rms);
    uint16_t* slots = reinterpret_cast<uint16_t*>(row);
    for (int c = 0; c < DIM; ++c)
        slots[c] = (uint16_t)((rq << 4) | (uint16_t)nearest_code((float)row[c]));
}

/// Float scratch (one 256-vector) for the decode rope kernel: the .bss has
/// room, and a 1 KB stack local would not fit the 1 KB core stack.
inline void rotate_row_f32(bf16* row) {
    static float w[DIM];
    for (int c = 0; c < DIM; ++c) w[c] = (float)row[c];
    to_domain(w, DIM, 0x1234u);
    for (int c = 0; c < DIM; ++c) row[c] = (bf16)w[c];
}

inline uint16_t rms_to_q_v(float rms) {
    int q = (int)(rms / RMS_STEP_V + 0.5f);
    q = q < 0 ? 0 : (q > 2047 ? 2047 : q);
    return (uint16_t)q;
}

inline int nearest_code5(float x) {
    int lo = 0, hi = 31;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > CB5[mid]) lo = mid + 1; else hi = mid;
    }
    return lo;
}

/// Pack one V row with 5-bit codes and an 11-bit rms (decode path).
inline void pack_row_f32_v(bf16* row) {
    static float w[DIM];
    float ss = 0.0f;
    for (int c = 0; c < DIM; ++c) { w[c] = (float)row[c]; ss += w[c] * w[c]; }
    const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)DIM)) : 0.0f;
    const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;
    for (int c = 0; c < DIM; ++c) w[c] *= inv;
    to_domain(w, DIM, 0x1234u);
    const uint16_t rq = rms_to_q_v(rms);
    uint16_t* slots = reinterpret_cast<uint16_t*>(row);
    for (int c = 0; c < DIM; ++c)
        slots[c] = (uint16_t)((rq << 5) | (uint16_t)nearest_code5(w[c]));
}

inline void pack_row_f32(bf16* row) {
    static float w[DIM];
    float ss = 0.0f;
    for (int c = 0; c < DIM; ++c) { w[c] = (float)row[c]; ss += w[c] * w[c]; }
    const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)DIM)) : 0.0f;
    const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;
    for (int c = 0; c < DIM; ++c) w[c] *= inv;
    to_domain(w, DIM, 0x1234u);
    const uint16_t rq = rms_to_q(rms);
    uint16_t* slots = reinterpret_cast<uint16_t*>(row);
    for (int c = 0; c < DIM; ++c)
        slots[c] = (uint16_t)((rq << 4) | (uint16_t)nearest_code(w[c]));
}

} // namespace tq4aie

#endif // __TQ4_AIE_H__
