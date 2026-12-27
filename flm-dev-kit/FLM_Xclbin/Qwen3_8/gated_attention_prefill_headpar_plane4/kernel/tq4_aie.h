// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file kernel/tq4_aie.h
/// \brief Qwen3.8 plane4 adapter for the shared TQ4 AIE primitives.
///
/// Derived from gated_attention_verify/kernels/tq4_aie.h (f6b6d2c5), trimmed
/// to the decode path the head-parallel prefill/verify kernel needs. The
/// vector LUT decoder lives on the hardware aie::lut<4, bf16> pair; the
/// scalar CB4_PAIRS table is deliberately not included.
#ifndef __TQ4_AIE_H__
#define __TQ4_AIE_H__

#include <aie_api/aie.hpp>
#include <aie_api/operators.hpp>
#include <math.h>
#include <stdint.h>

#include "common.h"
#include "tq4_aie_common.h"

namespace tq4aie {

constexpr int DIM = 256;
constexpr float INV_SQRT_DIM = 0.0625f;

using geom = flm::tq4::geometry<DIM, 16, 8, 8, 4>;
static_assert(geom::INV_SQRT == INV_SQRT_DIM, "INV_SQRT_DIM must match the geometry");

inline uint32_t lcg(uint32_t& s) { return flm::tq4::lcg(s); }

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
__attribute__((always_inline)) inline void init_lut(uint16_t* ab, uint16_t* cd) {
    flm::tq4::init_lut(ab, cd, CB4_BITS);
}

/// Inverse transform for one logical row of the attention y/o buffer.
__attribute__((noinline)) void from_domain_rows(float* y, int rows, int n,
                                                uint32_t seed) {
    FLM_TQ4_FROM_DOMAIN_ROWS(y, rows, n, seed, INV_SQRT_DIM);
}

#if defined(PLANE4_KV)
constexpr float RMS_STEP16 = flm::tq4::RMS_STEP16;

inline uint16_t rms_to_q16(float rms) { return flm::tq4::rms_to_q16(rms); }

/// The 16 key rms values of one 16-key chunk, as the score/probability scale.
inline aie::vector<bf16, 16> rms16_plane4(const uint16_t* q) {
    return flm::tq4::rms16_plane4<geom>(q, RMS_STEP16);
}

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
__attribute__((always_inline)) inline aie::vector<bf16, 32> decode32(
    const aie::vector<uint8_t, 16>& raw16, const uint16_t* ab,
    const uint16_t* cd) {
    const aie::vector<uint8_t, 32> raw = raw16.template grow<32>();
    const auto lo = aie::bit_and(raw, aie::broadcast<uint8_t, 32>((uint8_t)0x0F));
    const auto hi = aie::downshift(raw, 4);
    const auto zip = aie::interleave_zip(lo, hi, 1u);
    return lut_fetch32(zip.first, ab, cd);
}

/// 32 packed code bytes -> 64 bf16 centroids.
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

/// 2 KiB of packed codes -> 8 KiB bf16 in the V tile layout
/// `[half][db8][key8][8]`.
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

/// Fold the key rms into one head's 16 scores before the softmax.
inline aie::vector<bf16, 16> scale_scores_by_rms(aie::vector<bf16, 16> s,
                                                const aie::vector<bf16, 16>& rms) {
    return flm::tq4::scale_scores_by_rms<geom>(s, rms);
}

/// Fold the key rms into the probability operands before the P*V mmul.
template <int A>
inline void scale_probs_by_rms(aie::vector<bf16, A>& S0,
                               aie::vector<bf16, A>& S1,
                               const aie::vector<bf16, 16>& rms) {
    flm::tq4::scale_probs_by_rms<geom, A>(S0, S1, rms);
}
#endif  // PLANE4_KV

} // namespace tq4aie

#endif // __TQ4_AIE_H__
