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
///
/// These are exactly the values of CB4_BITS below / the host `tq4_cb`
/// (verify/npu/attn_layer.hpp): the packer's decision boundaries must sit on
/// the centroids the dequantiser's bf16 LUT actually returns.  The old table
/// was the same Lloyd-Max fit rounded to 5 decimal digits, i.e. up to one bf16
/// ulp off the LUT, which moved 0.14% of the codes to a neighbour.
constexpr float CB4[16] = {
    -2.734375f, -2.0625f, -1.6171875f, -1.2578125f, -0.94140625f, -0.65625f,
    -0.388671875f, -0.1279296875f, 0.1279296875f, 0.388671875f, 0.65625f,
    0.94140625f, 1.2578125f, 1.6171875f, 2.0625f, 2.734375f,
};

/// Slot layout: `slot = [12-bit rms_q][4-bit code]`, rms = RMS_MIN + rms_q*step.
/// The real model's per-head K/V rms spans ~0.28 .. 5.4 (K ~1.1-1.6), so the
/// range is [0, 16]: step 0.0039, relative error <= 0.4% at rms 0.5.  The old
/// [0.02, 0.8] range saturated every K vector and large V vectors.
///
/// M0: V used to carry a 5-bit code and an 11-bit rms in the same 16-bit slot;
/// both planes now use this layout so the target 4-bit plane can share the
/// dequantiser and the rms stream.
constexpr float RMS_MIN  = 0.0f;
constexpr float RMS_STEP = 16.0f / 4095.0f;

/// CB4 as bf16 bit patterns, in code order.
constexpr uint16_t CB4_BITS[16] = {
    0xC02F, 0xC004, 0xBFCF, 0xBFA1, 0xBF71, 0xBF28, 0xBEC7, 0xBE03,
    0x3E03, 0x3EC7, 0x3F28, 0x3F71, 0x3FA1, 0x3FCF, 0x4004, 0x402F,
};

/// Fill the 16-entry table pair used by both planes: [v0..v15][v0..v15].
inline void init_lut(uint16_t* ab, uint16_t* cd) {
    for (int i = 0; i < 16; i++) {
        ab[i] = ab[i + 16] = CB4_BITS[i];
        cd[i] = cd[i + 16] = CB4_BITS[i];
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

/// V dequant via the same 16-entry LUT as K (M0: V is 4-bit now).
__attribute__((noinline)) void dequant_slots_v(bf16* buf, int n,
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

/// Index of the centroid nearest to `x`, matching the host `tq4::nearest`.
///
/// The binary search alone finds the first centroid above `x` (lower_bound),
/// which rounds every value up to the next code; when `x` lies just under a
/// centroid boundary that is not the nearest one. One comparison against the
/// previous centroid fixes it (and keeps the tie rule: a tie with `lo - 1`
/// stays at `lo`, like the host's strict `<`).
inline int nearest_code(float x) {
    int lo = 0, hi = 15;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (x > CB4[mid]) lo = mid + 1; else hi = mid;
    }
    if (lo > 0 && fabsf(x - CB4[lo - 1]) < fabsf(x - CB4[lo])) lo--;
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

/// Pack one V row exactly like a K row: 4-bit codes and a 12-bit rms.
inline void pack_row_f32_v(bf16* row) {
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

#if defined(PLANE4_KV)
// ==========================================================================
// The true 4-bit plane (TQ4_4BIT_PLAN.md, Fix A layout).
//
// The CT receives one CU's head slice as 2 KiB of codes (16 keys x 128 B for
// that head, sliced out of the column's 4096-B chunk where key stride is
// 256 B and head offset 128) plus a 64-B rms vector for the core's head. The
// memtile has already transposed the head's codes to
// [db16][key][8 B], so `expand_codes` walks 16 x 16 groups of 16 codes and
// writes the [db8=32][key=16][dim8] bf16 tile the mmuls consume.
// ==========================================================================

constexpr float RMS_STEP16 = 16.0f / 65535.0f;   ///< plane4 u16 rms step

/// `round(rms / (16/65535))`, clamped to [0, 65535] -- the host `rms_to_q16`.
inline uint16_t rms_to_q16(float rms) {
    int q = (int)(rms * (65535.0f / 16.0f) + 0.5f);
    q = q < 0 ? 0 : (q > 65535 ? 65535 : q);
    return (uint16_t)q;
}

/// The 16 key rms values of one chunk, as the score/probability scale.
/// Slots are 32-bit words (u16 in the low half) so every append offset and run
/// stays word-aligned; `q` is the u16 at the start of a 64-B head block.
inline aie::vector<bf16, 16> rms16_plane4(const uint16_t* q) {
    float f[16];
    for (int j = 0; j < 16; j++) f[j] = (float)q[2 * j] * RMS_STEP16;
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::load_v<16>(f));
    return acc.to_vector<bf16>();
}

/// One source byte (two 4-bit codes: low nibble = even dim) as the two bf16
/// centroids it expands to, packed low half first.  The destination pair is
/// always *adjacent* (dims 2b, 2b+1 of the same 8-dim block), so a byte becomes
/// one 32-bit store and a 16-B destination run becomes one 4-word vector store.
constexpr uint32_t cb_pair(uint8_t v) {
    return (uint32_t)CB4_BITS[v & 0xF] | ((uint32_t)CB4_BITS[v >> 4] << 16);
}

/// The 1 KiB byte -> centroid-pair table, built at compile time so it lands in
/// .rodata: no init code and no reliance on a zeroed .bss (Peano's CDO loader
/// does not zero it, see the ping/pong selectors in the kernels).
struct cb_pair_table {
    uint32_t v[256];
    constexpr cb_pair_table() : v() {
        for (int i = 0; i < 256; i++) v[i] = cb_pair((uint8_t)i);
    }
};
inline constexpr cb_pair_table CB4_PAIRS{};

/// 2 KiB of packed codes -> 8 KiB bf16 `[db8][key][dim8]`.
///
/// Byte `b` of key `t`'s 8-B group holds dims `16g+2b` (low nibble) and
/// `16g+2b+1` (high nibble); `db8 = 2g + b/4`. This is the mapping
/// `/tmp/opencode/m3`'s expand_probe proved byte-exact against the production
/// `dequant_slots_*`, and it is what makes the LUT path and the codebook
/// expansion agree.
///
/// **Vectorised 2026-12-14.** The first version wrote two 16-bit centroids per
/// source byte (4096 scalar stores per chunk). The expand is on the critical
/// path -- the 4-bit plane moves 4x less DDR than the 16-bit slots, so the CT
/// is compute-bound, and doubling the expand measurably added 257 ms/row at
/// 8.4k -- while the bytes of a key's half (b = h*4..h*4+4) land in one
/// contiguous, 16-B-aligned run of the destination. So one uint32 load, four
/// table lookups and one 16-bit-times-eight vector store replace eight 16-bit
/// stores; two keys are merged into one native 256-bit store, so a chunk is 256
/// stores instead of 4096. Measured: 336.9 -> 225.2 ms/row at 8.4k (16-bit
/// path 193.8), exact-512 still byte-identical.
__attribute__((noinline)) void expand_codes(const uint8_t* __restrict codes,
                                            bf16* __restrict out) {
    constexpr int DB16 = DIM / 16;             // 16 groups of 16 dims
    constexpr int DB8 = DIM / 8;               // 32 groups of 8 dims
    uint32_t* out32 = (uint32_t*)out;
    for (int g = 0; g < DB16; g++) {
        for (int t = 0; t < 16; t += 2) {
            const uint8_t* key = codes + g * (16 * 8) + t * 8;
            for (int h = 0; h < 2; h++) {
                const uint32_t s0 = *(const uint32_t*)(key + h * 4);
                const uint32_t s1 = *(const uint32_t*)(key + 8 + h * 4);
                // Two keys' 8 dims are contiguous in the destination, so this
                // is one 256-bit (8-word) store -- the native vector width.
                const aie::vector<uint32_t, 8> w(
                    CB4_PAIRS.v[s0 & 0xFF], CB4_PAIRS.v[(s0 >> 8) & 0xFF],
                    CB4_PAIRS.v[(s0 >> 16) & 0xFF], CB4_PAIRS.v[s0 >> 24],
                    CB4_PAIRS.v[s1 & 0xFF], CB4_PAIRS.v[(s1 >> 8) & 0xFF],
                    CB4_PAIRS.v[(s1 >> 16) & 0xFF], CB4_PAIRS.v[s1 >> 24]);
                aie::store_v(out32 + (2 * g + h) * (int)(16 * 8 / 2) + t * 4, w);
            }
        }
    }
}

/// 2 KiB of packed codes -> 8 KiB bf16 in the **V tile layout**.
///
/// `expand_codes` above writes the K tile, `[db8=32][key=16][8 dims]`, which is
/// what `_attn_qk` walks: it transposes keys 0..7 and 8..15 of one dim block.
/// `attn_fv` does not -- it walks v in half-chunk planes,
/// `[half=2][db8=32][key=8][8 dims]`, with the key half at `+size_B*colQ`, and
/// `attn_kv` accumulated into the same y as the 16-bit path.  That is the
/// layout the V4 memtile's `v_order` produces and the one the one-CT scoring
/// probe's `expand_v_tile_` writes; feeding it `expand_codes`' K order instead
/// pairs each output dim block with the wrong source block *and* the wrong key
/// half, which reads as an attenuated, directionless attention output (layer 3
/// h2 rms 0.2409 against V4's 0.3398, cosine 0.9933).
///
/// Byte `b` of key `t`'s 8-B group holds dims `16g+2b` (low nibble) and
/// `16g+2b+1` (high nibble); head 0's keys 0..7 fill the first half, keys 8..15
/// the second.
__attribute__((noinline)) void expand_codes_v(const uint8_t* __restrict codes,
                                              bf16* __restrict out) {
    constexpr int DB16 = DIM / 16;             // 16 groups of 16 dims
    constexpr int HALF32 = (DIM / 8) * 32;     // 1024 words: keys 0..7 of a half
    uint32_t* out32 = (uint32_t*)out;
    for (int g = 0; g < DB16; g++) {
        for (int t = 0; t < 16; t += 2) {
            const uint8_t* key = codes + g * (16 * 8) + t * 8;
            const int half = t >> 3;
            const int k8 = t & 7;
            for (int h = 0; h < 2; h++) {
                const uint32_t s0 = *(const uint32_t*)(key + h * 4);
                const uint32_t s1 = *(const uint32_t*)(key + 8 + h * 4);
                // Same 256-bit store as the K form; keys t and t+1 always land
                // in one half here because the loop steps two at a time.
                const aie::vector<uint32_t, 8> w(
                    CB4_PAIRS.v[s0 & 0xFF], CB4_PAIRS.v[(s0 >> 8) & 0xFF],
                    CB4_PAIRS.v[(s0 >> 16) & 0xFF], CB4_PAIRS.v[s0 >> 24],
                    CB4_PAIRS.v[s1 & 0xFF], CB4_PAIRS.v[(s1 >> 8) & 0xFF],
                    CB4_PAIRS.v[(s1 >> 16) & 0xFF], CB4_PAIRS.v[s1 >> 24]);
                // 8 dims each at bf16 index half*2048 + (2g+h)*64 + k8*8, i.e.
                // the word index half*1024 + (2g+h)*32 + k8*4.
                aie::store_v(out32 + half * HALF32 + (2 * g + h) * (8 * 8 / 2) +
                                 k8 * 4,
                             w);
            }
        }
    }
}

/// Pack one 256-dim bf16 row into 128 B of codes + its u16 rms.
/// Mirrors the host `pack_row_k4`: rms of the row, normalise, rotate with
/// `to_domain`, nearest centroid, low nibble = even dim.
inline void pack_row_plane4(const bf16* row, uint8_t* codes128,
                            uint16_t* rms_slot) {
    static float w[DIM];
    float ss = 0.0f;
    for (int c = 0; c < DIM; ++c) {
        w[c] = (float)row[c];
        ss += w[c] * w[c];
    }
    const float rms = ss > 0.0f ? 1.0f / flm_rsqrt(ss * (1.0f / (float)DIM)) : 0.0f;
    const float inv = rms > 0.0f ? 1.0f / rms : 0.0f;
    for (int c = 0; c < DIM; ++c) w[c] *= inv;
    to_domain(w, DIM, 0x1234u);
    *rms_slot = rms_to_q16(rms);
    for (int c = 0; c < DIM / 2; ++c)
        codes128[c] = (uint8_t)(nearest_code(w[2 * c]) |
                                (nearest_code(w[2 * c + 1]) << 4));
}

#endif  // PLANE4_KV

} // namespace tq4aie

#endif // __TQ4_AIE_H__
