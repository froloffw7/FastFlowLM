// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kernels/tq4_aie.h
/// \brief Qwen3.8 adapter over the shared TQ4 AIE primitives.
///
/// The geometry-parameterised implementation lives in
/// common/kernel/tq4_aie_common.h; this file owns the Qwen3.8 geometry
/// (head_dim 256, 16-key chunks, 8 query rows, 4-byte rms slots, partial RoPE
/// with ROTARY_DIM = 64), the codebook tables and the packer scratch. The
/// wrappers keep the exact names, signatures, attributes and static storage of
/// the original implementation so the generated kernel `.o` files stay
/// byte-identical.
///
/// Qwen3.8 rotates only dims [0, 64) of each 256-dim head, then the codec's
/// full-256 WHT runs in `rotate_row_f32`/`pack_row_*`: `ROTARY_DIM` is the
/// rotation window, `DH` the domain-transform size. See
/// flm::tq4::rope_geometry in the common header.
#ifndef __TQ4_AIE_H__
#define __TQ4_AIE_H__

#include <aie_api/aie.hpp>
#include <aie_api/operators.hpp>
#include <math.h>

#include "flm_rsqrt.h"
#include <stdint.h>

// The packers below call the unit's flm_rsqrt().
#define TQ4_AIE_HAS_RSQRT 1
#include "tq4_aie_common.h"

namespace tq4aie {

constexpr int DIM = 256;   ///< head_dim of the full-attention layers
/// 1/sqrt(DIM); a constant because AIE C++ has no libm sqrtf here.
constexpr float INV_SQRT_DIM = 0.0625f;

/// Qwen3.8 codec geometry: DH=256, KEYS=16, DB=8, L_TOKENS=8, 4-B rms slot.
/// ROTARY_DIM defaults to DH here; rope.cc specialises rope_geometry with the
/// model_spec ROPE_DIM (64) for the partial rotation.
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

constexpr bool cb4_bits_match_common() {
    for (int i = 0; i < 16; i++)
        if (CB4_BITS[i] != flm::tq4::CB4_BITS[i]) return false;
    return true;
}
static_assert(cb4_bits_match_common(),
              "the Qwen3.8 codebook must match the shared flm::tq4 codebook");

/// Fill the 16-entry table pair used by both planes: [v0..v15][v0..v15].
inline void init_lut(uint16_t* ab, uint16_t* cd) {
    flm::tq4::init_lut(ab, cd, CB4_BITS);
}

/// 4-bit K dequant via the 16-entry LUT (same mapping as the prefill core).
__attribute__((noinline)) void dequant_slots_lut(bf16* buf, int n,
                                                 const uint16_t* ab,
                                                 const uint16_t* cd) {
    FLM_TQ4_DEQUANT_SLOTS_LUT(buf, n, ab, cd);
}

/// The 16 key RMS values of a packed tile.
///
/// The plane is laid out as [dim block 8][16 keys][8 dims], and every slot of
/// a key carries the same [rms|code] header, so the first slot of each key's
/// 8-dim group is enough.  Returns the scale for that key's scores (K) or
/// probabilities (V); RMS_MIN is 0 for both formats.
inline aie::vector<bf16, 16> slot_rms16(const bf16* buf, int shift, float step) {
    return flm::tq4::slot_rms16<geom>(buf, shift, step);
}

/// V dequant via the same 16-entry LUT as K (M0: V is 4-bit now).
__attribute__((noinline)) void dequant_slots_v(bf16* buf, int n,
                                               const uint16_t* ab,
                                               const uint16_t* cd) {
    FLM_TQ4_DEQUANT_SLOTS_V(buf, n, ab, cd);
}

/// f = g^-1 = (WHT, 1/sqrt(n), signs).
///
/// Spelled as the composition of the shared primitives rather than one call to
/// flm::tq4::from_domain: this is an emitted (noinline) function, and keeping
/// its statement order is what makes the generated code byte-identical.
__attribute__((noinline)) void from_domain(float* a, int n, uint32_t seed) {
    flm::tq4::wht(a, n);
    for (int i = 0; i < n; ++i) a[i] *= INV_SQRT_DIM;
    flm::tq4::apply_signs(a, n, seed);
}

/// Inverse transform for one logical row of the attention `y`/`o` buffer.
/// See flm::tq4::from_domain_rows: y is stored as 8x8 blocks and the
/// butterflies are mapped through that layout.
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

/// bf16 in-place 256-point WHT (one rounding per stage, like a bf16 add).
inline void wht_bf16(bf16* a, int n) { flm::tq4::wht_bf16(a, n); }

/// to_domain in bf16: signs, WHT, 1/sqrt(n).
inline void rotate_row_bf16(bf16* a) {
    flm::tq4::rotate_row_bf16<geom>(a, 0x1234u, INV_SQRT_DIM);
}

inline uint16_t rms_to_q(float rms) { return flm::tq4::rms_to_q(rms, RMS_STEP); }

/// Index of the centroid nearest to `x`, matching the host `tq4::nearest`.
inline int nearest_code(float x) { return flm::tq4::nearest_code(x, CB4); }

/// Pack one 256-dim bf16 row in place: rms header + 4-bit codes in the rotated
/// domain, exactly the layout `dequant_slots_lut` reads back.
inline void pack_row_bf16(bf16* row) {
    flm::tq4::pack_row_bf16<geom>(row, 0x1234u, INV_SQRT_DIM, RMS_STEP, CB4);
}

/// Float scratch (one 256-vector) for the decode rope kernel: the .bss has
/// room, and a 1 KB stack local would not fit the 1 KB core stack.
inline void rotate_row_f32(bf16* row) {
    static float w[DIM];
    flm::tq4::rotate_row_f32<geom>(row, w, 0x1234u, INV_SQRT_DIM);
}

/// Pack one V row exactly like a K row: 4-bit codes and a 12-bit rms.
inline void pack_row_f32_v(bf16* row) {
    static float w[DIM];
    FLM_TQ4_PACK_ROW_F32(geom, row, w, 0x1234u, INV_SQRT_DIM, RMS_STEP, CB4);
}

inline void pack_row_f32(bf16* row) {
    static float w[DIM];
    FLM_TQ4_PACK_ROW_F32(geom, row, w, 0x1234u, INV_SQRT_DIM, RMS_STEP, CB4);
}

/// Fold the key rms into one head's 16 K scores before the softmax (the K tile
/// is codebook-only). One bf16 multiply per score.
inline aie::vector<bf16, 16> scale_scores_by_rms(aie::vector<bf16, 16> s,
                                                const aie::vector<bf16, 16>& rms) {
    return flm::tq4::scale_scores_by_rms<geom>(s, rms);
}

/// Fold the key rms into the probability operands before the P*V mmul (the V
/// tile is codebook-only).
template <int A>
inline void scale_probs_by_rms(aie::vector<bf16, A>& S0,
                               aie::vector<bf16, A>& S1,
                               const aie::vector<bf16, 16>& rms) {
    flm::tq4::scale_probs_by_rms<geom, A>(S0, S1, rms);
}

#if defined(PLANE4_KV)
// ==========================================================================
// The true 4-bit plane (TQ4_4BIT_PLAN.md, Fix A layout).
//
// The CT receives one CU's head slice as 2 KiB of codes (16 keys x 128 B for
// that head, sliced out of the column's 4096-B chunk where key stride is
// 256 B and head offset 128) plus a 64-B rms vector for the core's head. The
// memtile has already transposed the head's codes to [db16][key][8 B], so
// `expand_codes` walks 16 x 16 groups of 16 codes and writes the
// [db8=32][key=16][dim8] bf16 tile the mmuls consume.
// ==========================================================================

/// plane4 u16 rms step (same format constant as the common header).
constexpr float RMS_STEP16 = flm::tq4::RMS_STEP16;

/// `round(rms / (16/65535))`, clamped to [0, 65535] -- the host `rms_to_q16`.
inline uint16_t rms_to_q16(float rms) { return flm::tq4::rms_to_q16(rms); }

/// The 16 key rms values of one chunk, as the score/probability scale.
/// Slots are 32-bit words (u16 in the low half) so every append offset and run
/// stays word-aligned; `q` is the u16 at the start of a 64-B head block.
inline aie::vector<bf16, 16> rms16_plane4(const uint16_t* q) {
    return flm::tq4::rms16_plane4<geom>(q, RMS_STEP16);
}

/// One source byte (two 4-bit codes: low nibble = even dim) as the two bf16
/// centroids it expands to, packed low half first.
constexpr uint32_t cb_pair(uint8_t v) { return flm::tq4::cb_pair(v, CB4_BITS); }

/// The 1 KiB byte -> centroid-pair table, built at compile time so it lands in
/// .rodata: no init code and no reliance on a zeroed .bss (Peano's CDO loader
/// does not zero it, see the ping/pong selectors in the kernels). Kept for the
/// scalar reference path / host checks; the plane4 kernels decode through the
/// hardware LUT pair below instead.
inline constexpr flm::tq4::cb_pair_table CB4_PAIRS{};

/// Hardware 4-bit LUT gather: 32 nibbles -> 32 bf16 centroids in one
/// `vldb.4x16` pair (AB and CD must live in different memory banks, 0 and 3).
using p4_lut_t = aie::lut<4, bf16>;

__attribute__((always_inline)) inline aie::vector<bf16, 32> lut_fetch32(
    const aie::vector<uint8_t, 32>& idx, const uint16_t* ab,
    const uint16_t* cd) {
    const p4_lut_t lut(16, (const bf16*)ab, (const bf16*)cd);
    aie::parallel_lookup<uint8_t, p4_lut_t, aie::lut_oor_policy::truncate>
        lookup(lut, /*step_bits=*/0);
    return lookup.fetch(idx);
}

/// 16 packed code bytes -> 32 bf16 centroids, low nibble first (even dim).
/// Bit-identical to cb_pair() over every byte 0x00..0xFF: the LUT holds the
/// same CB4_BITS entries, and the nibble split/zip matches expand_codes' order.
__attribute__((always_inline)) inline aie::vector<bf16, 32> decode32(
    const aie::vector<uint8_t, 16>& raw16, const uint16_t* ab,
    const uint16_t* cd) {
    const aie::vector<uint8_t, 32> raw = raw16.template grow<32>();
    const auto lo = aie::bit_and(raw, aie::broadcast<uint8_t, 32>((uint8_t)0x0F));
    const auto hi = aie::downshift(raw, 4);
    const auto zip = aie::interleave_zip(lo, hi, 1u);
    return lut_fetch32(zip.first, ab, cd);
}

/// 32 packed code bytes -> 64 bf16 centroids (Inkling-2 decode64 order).
__attribute__((always_inline)) inline aie::vector<bf16, 64> decode64(
    const aie::vector<uint8_t, 32>& raw32, const uint16_t* ab,
    const uint16_t* cd) {
    const aie::vector<uint8_t, 64> raw = raw32.template grow<64>();
    const auto lo = aie::bit_and(raw, aie::broadcast<uint8_t, 64>((uint8_t)0x0F));
    const auto hi = aie::downshift(raw, 4);
    const auto zip = aie::interleave_zip(lo, hi, 1u);
    const aie::vector<uint8_t, 64> nib = zip.first;
    return aie::concat(lut_fetch32(nib.template extract<32>(0), ab, cd),
                       lut_fetch32(nib.template extract<32>(1), ab, cd));
}

/// 2 KiB of packed codes -> 8 KiB bf16 `[db8][key][dim8]` (the K tile).
///
/// For one 16-dim code group g the 128 source bytes are 16 keys x 8 B; each
/// key's h=0 half (bytes 0..3, dims 0..7) and h=1 half (bytes 4..7, dims
/// 8..15) become one 256-B output plane db8 = 2g + h. interleave_unzip splits
/// the two word streams, decode64 expands each 8-key half, and the two halves
/// are stored back to back (keys 0..15) exactly as the scalar expander did.
__attribute__((noinline)) void expand_codes(const uint8_t* __restrict codes,
                                            bf16* __restrict out,
                                            const uint16_t* __restrict ab,
                                            const uint16_t* __restrict cd) {
    constexpr int DB16 = geom::DH / 16;
    constexpr int KEYS = geom::KEYS;
    constexpr int DB = geom::DB;
    static_assert(KEYS == 16 && DB == 8, "plane4 expands 16-key, 8-B code groups");
    for (int g = 0; g < DB16; g++) {
        const uint32_t* cw =
            (const uint32_t*)(codes + g * (KEYS * DB));  // 128 B = 32 words
        const aie::vector<uint32_t, 16> w0 = aie::load_v<16>(cw);
        const aie::vector<uint32_t, 16> w1 = aie::load_v<16>(cw + 16);
        const auto halves = aie::interleave_unzip(w0, w1, 1u);
        const aie::vector<uint8_t, 64> b0 =
            halves.first.template cast_to<uint8_t>();
        const aie::vector<uint8_t, 64> b1 =
            halves.second.template cast_to<uint8_t>();
        bf16* const o0 = out + (2 * g + 0) * (KEYS * DB);
        bf16* const o1 = out + (2 * g + 1) * (KEYS * DB);
        aie::store_v(o0, decode64(b0.template extract<32>(0), ab, cd));
        aie::store_v(o0 + 64, decode64(b0.template extract<32>(1), ab, cd));
        aie::store_v(o1, decode64(b1.template extract<32>(0), ab, cd));
        aie::store_v(o1 + 64, decode64(b1.template extract<32>(1), ab, cd));
    }
}

/// 2 KiB of packed codes -> 8 KiB bf16 in the **V tile layout**
/// `[half][db8][key8][8]`: the same decoded planes as expand_codes, with keys
/// 0..7 in half 0 and keys 8..15 in half 1 (see flm::tq4::expand_codes_v).
__attribute__((noinline)) void expand_codes_v(const uint8_t* __restrict codes,
                                              bf16* __restrict out,
                                              const uint16_t* __restrict ab,
                                              const uint16_t* __restrict cd) {
    constexpr int DB16 = geom::DH / 16;
    constexpr int KEYS = geom::KEYS;
    constexpr int DB = geom::DB;
    constexpr int HALF = geom::DH * KEYS / 2;  // bf16 per key half
    static_assert(KEYS == 16 && DB == 8, "plane4 expands 16-key, 8-B code groups");
    for (int g = 0; g < DB16; g++) {
        const uint32_t* cw =
            (const uint32_t*)(codes + g * (KEYS * DB));  // 128 B = 32 words
        const aie::vector<uint32_t, 16> w0 = aie::load_v<16>(cw);
        const aie::vector<uint32_t, 16> w1 = aie::load_v<16>(cw + 16);
        const auto halves = aie::interleave_unzip(w0, w1, 1u);
        const aie::vector<uint8_t, 64> b0 =
            halves.first.template cast_to<uint8_t>();
        const aie::vector<uint8_t, 64> b1 =
            halves.second.template cast_to<uint8_t>();
        bf16* const o0 = out + (2 * g + 0) * (KEYS / 2 * DB);
        bf16* const o1 = out + (2 * g + 1) * (KEYS / 2 * DB);
        aie::store_v(o0, decode64(b0.template extract<32>(0), ab, cd));
        aie::store_v(o0 + HALF, decode64(b0.template extract<32>(1), ab, cd));
        aie::store_v(o1, decode64(b1.template extract<32>(0), ab, cd));
        aie::store_v(o1 + HALF, decode64(b1.template extract<32>(1), ab, cd));
    }
}

/// Pack one 256-dim bf16 row into 128 B of codes + its u16 rms.
/// Mirrors the host `pack_row_k4`: rms of the row, normalise, rotate with
/// `to_domain`, nearest centroid, low nibble = even dim.
inline void pack_row_plane4(const bf16* row, uint8_t* codes128,
                            uint16_t* rms_slot) {
    static float w[DIM];
    FLM_TQ4_PACK_ROW_PLANE4(geom, row, codes128, rms_slot, w, 0x1234u,
                           INV_SQRT_DIM, CB4);
}

#endif  // PLANE4_KV

} // namespace tq4aie

#endif // __TQ4_AIE_H__
