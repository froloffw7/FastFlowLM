// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4_plane4.hpp
/// \brief The true 4-bit KV plane (M2): 128 B of Lloyd-Max codes plus a 16-bit
///        RMS per head and key, 1040 B per key for the whole cache.
///
/// This is the host side of the format in `TQ4_4BIT_PLAN.md` §2.1, meant to
/// replace the 16-bit-slot `tq4_plane.hpp` once the verify/prefill kernels read
/// codes directly. `tq4_plane.hpp` stays untouched so the working engine keeps
/// its slot format.
///
/// One KV BO per layer, four contiguous regions (the layout is shared with the
/// host shim (M3) and the engine (M4) -- do not reorder the regions):
///
///   [0]                    K codes : MAX_L * 512 B   (4 heads x 128 B/key)
///   [KC]                   V codes : MAX_L * 512 B
///   [VC]                   K rms   : MAX_L * 8 B     ([t/16][head 4][t%16] u16)
///   [VC + MAX_L*8]         V rms   : MAX_L * 8 B
///   total MAX_L * 1040 B             (the old bf16 plane is MAX_L * 4096 B)
///
/// Code of key `t`, head `h`, dimension `d` (0..255):
///   byte  = k_code_at(t) / v_code_at(t) + h*128 + d/2
///   value = index into the same 16-entry `tq4_cb` Lloyd-Max table as K
///   low nibble  = even d, high nibble = odd d   (natural dim order 0..255)
/// The RMS of key `t`, head `h` is the little-endian u16 at
///   rms_at(t,h) = rms_base + (t/16)*128 + h*32 + (t%16)*2
/// stored as `round(rms / (16/65535))`: 16 bits covering [0, 16], 16x finer
/// than the 12-bit field in the old 16-bit slot (4095 -> 65535 steps).
///
/// **MAX_L must be a multiple of 16** (RMS_BLOCK_KEYS): the RMS region is
/// `MAX_L * 8` bytes, which only covers the `[t/16][head][t%16]` blocks when
/// the last 16-key group is full. `attn_layout::build` already guarantees a
/// multiple of PREFILL_CHUNK == 128; `plane4_layout::build` rejects any other
/// height with `std::invalid_argument`, because a partial block would make the
/// K-RMS region overrun into the V-RMS region.
///
/// The encoded byte order and the u16 are little-endian: both are what an x86
/// or AArch64 LE host writes with a plain `memcpy`, and what the NPU reads.
#ifndef __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__
#define __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "typedef.hpp"
#include "verify/npu/tq4.hpp"

namespace qwen38::tq4 {

/// Same rotation seed as the kernel and `attn_layer.hpp`'s `tq4_seed`.
inline constexpr uint32_t PLANE4_SEED = 0x1234u;

inline constexpr int PLANE4_HEADS = 4;            ///< KV heads per layer
inline constexpr int PLANE4_DH = DIM;             ///< head dim (256)
inline constexpr size_t PLANE4_CODE_BYTES = DIM / 2;                  ///< 128
inline constexpr size_t PLANE4_KEY_CODE_BYTES =
    PLANE4_HEADS * PLANE4_CODE_BYTES;                                 ///< 512
inline constexpr size_t PLANE4_RMS_KEY_BYTES =
    PLANE4_HEADS * sizeof(uint16_t);                                  ///< 8
inline constexpr size_t PLANE4_RMS_BLOCK_KEYS = 16;                   ///< [t/16]
inline constexpr size_t PLANE4_RMS_BLOCK_BYTES =
    PLANE4_RMS_BLOCK_KEYS * PLANE4_RMS_KEY_BYTES;                     ///< 128
inline constexpr float PLANE4_RMS_STEP = 16.0f / 65535.0f;

/// Bytes per key of the whole plane: 512 + 512 + 8 + 8 = 1040.
inline constexpr size_t PLANE4_KEY_BYTES =
    2 * PLANE4_KEY_CODE_BYTES + 2 * PLANE4_RMS_KEY_BYTES;
static_assert(PLANE4_KEY_BYTES == 1040, "4-bit plane must be 1040 B/key");

/// Byte offsets of the four regions of one layer's KV BO.
/// `build()` fills them; the accessors are the only place the arithmetic is
/// written, exactly like `attn_layout::k_code_at` on the engine side.
struct plane4_layout {
    size_t max_l = 0;    ///< plane height in keys (multiple of 16)
    size_t k_codes = 0;  ///< K codes, MAX_L * 512 B
    size_t v_codes = 0;  ///< V codes, MAX_L * 512 B
    size_t k_rms = 0;    ///< K rms, MAX_L * 8 B
    size_t v_rms = 0;    ///< V rms, MAX_L * 8 B
    size_t total = 0;    ///< MAX_L * 1040 B

    static constexpr int HEADS = PLANE4_HEADS;
    static constexpr int DH = PLANE4_DH;
    static constexpr size_t CODE_BYTES = PLANE4_CODE_BYTES;
    static constexpr size_t RMS_KEY_BYTES = PLANE4_RMS_KEY_BYTES;
    static constexpr size_t RMS_BLOCK_KEYS = PLANE4_RMS_BLOCK_KEYS;

    static plane4_layout build(size_t max_l) {
        // Hard error, not an assert: under NDEBUG a partial last RMS block
        // would silently overrun into the V-RMS region (see the file header).
        if (max_l % PLANE4_RMS_BLOCK_KEYS != 0)
            throw std::invalid_argument(
                "plane4_layout: MAX_L must be a multiple of 16");
        plane4_layout l;
        l.max_l = max_l;
        l.k_codes = 0;
        l.v_codes = l.k_codes + max_l * PLANE4_KEY_CODE_BYTES;
        l.k_rms = l.v_codes + max_l * PLANE4_KEY_CODE_BYTES;
        l.v_rms = l.k_rms + max_l * PLANE4_RMS_KEY_BYTES;
        l.total = l.v_rms + max_l * PLANE4_RMS_KEY_BYTES;
        return l;
    }

    /// MAX_L * 1040.
    size_t bytes() const { return total; }
    /// Key stride of one code plane (512 B), in bytes.
    static constexpr size_t key_code_bytes() { return PLANE4_KEY_CODE_BYTES; }
    /// Head stride inside a key's codes (128 B).
    static constexpr size_t head_code_bytes() { return PLANE4_CODE_BYTES; }

    /// Where key `t`'s K codes begin: contract is `t * 512`.
    size_t k_code_at(int t) const {
        return k_codes + (size_t)t * PLANE4_KEY_CODE_BYTES;
    }
    /// Where key `t`'s V codes begin: `KC + t * 512`.
    size_t v_code_at(int t) const {
        return v_codes + (size_t)t * PLANE4_KEY_CODE_BYTES;
    }
    /// Byte offset of the 128-B RMS block that holds key `t` (all 4 heads).
    size_t rms_block_at(int t) const {
        return ((size_t)t / PLANE4_RMS_BLOCK_KEYS) * PLANE4_RMS_BLOCK_BYTES;
    }
    /// Where key `t`'s K RMS (head `h`) u16 starts:
    /// `VC + (t/16)*128 + h*32 + (t%16)*2`.
    size_t k_rms_at(int t, int h) const {
        return k_rms + rms_block_at(t) +
               (size_t)h * (PLANE4_RMS_BLOCK_KEYS * sizeof(uint16_t)) +
               ((size_t)t % PLANE4_RMS_BLOCK_KEYS) * sizeof(uint16_t);
    }
    /// Same for V, past the whole K-RMS region.
    size_t v_rms_at(int t, int h) const {
        return v_rms + rms_block_at(t) +
               (size_t)h * (PLANE4_RMS_BLOCK_KEYS * sizeof(uint16_t)) +
               ((size_t)t % PLANE4_RMS_BLOCK_KEYS) * sizeof(uint16_t);
    }

    /// Pointer forms: `codes` is a key's 128-B code row, `rms` its u16 slot.
    uint8_t* k_codes_at(uint8_t* bo, int t, int h) const {
        return bo + k_code_at(t) + (size_t)h * PLANE4_CODE_BYTES;
    }
    uint8_t* v_codes_at(uint8_t* bo, int t, int h) const {
        return bo + v_code_at(t) + (size_t)h * PLANE4_CODE_BYTES;
    }
    uint16_t* k_rms_ptr(uint8_t* bo, int t, int h) const {
        return reinterpret_cast<uint16_t*>(bo + k_rms_at(t, h));
    }
    uint16_t* v_rms_ptr(uint8_t* bo, int t, int h) const {
        return reinterpret_cast<uint16_t*>(bo + v_rms_at(t, h));
    }
};

/// `round(rms / (16/65535))`, clamped to [0, 65535]. 0 stays 0.
inline uint16_t rms_to_q16(float rms) {
    long q = std::lround(rms / PLANE4_RMS_STEP);
    if (q < 0) q = 0;
    if (q > 65535) q = 65535;
    return (uint16_t)q;
}

/// Inverse of `rms_to_q16`, the factor the kernel applies after `to_float`.
inline float q16_to_rms(uint16_t q) { return (float)q * PLANE4_RMS_STEP; }

/// Little-endian u16 load/store for the RMS slots (unaligned-safe).
inline uint16_t load_rms16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}
inline void store_rms16(uint8_t* p, uint16_t v) {
    std::memcpy(p, &v, sizeof(v));
}

/// Pack one K head vector (`v`, 256 floats) into 128 B of codes plus the u16
/// RMS slot. Returns the raw RMS (before quantisation), like `pack_row`.
/// Codes: `d/2` byte, low nibble = even `d`.
inline float pack_row_k4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes128, uint16_t* rms_slot) {
    const float rms = pack(v, DIM, 4, seed, cb, codes128);
    *rms_slot = rms_to_q16(rms);
    return rms;
}

/// Pack one V head vector: the format is identical to K (M0 removed the
/// 5-bit V code and its 11-bit RMS), so this is the same call.
inline float pack_row_v4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes128, uint16_t* rms_slot) {
    return pack_row_k4(v, seed, cb, codes128, rms_slot);
}

/// Dequantise one head back to the bf16 values the kernel's scratch holds:
/// codes -> centroids, inverse rotation, multiply by the (16-bit) RMS, round
/// to bf16. `out` is 256 floats (bf16-valued, which is what the engine writes
/// into the cache). Passing `rms_out` also returns the decoded RMS.
inline void unpack_row4(const uint8_t* codes128, uint16_t rms, const float* cb,
                        float* out, float* rms_out = nullptr) {
    for (int d = 0; d < DIM; ++d)
        out[d] = cb[(codes128[d >> 1] >> (4 * (d & 1))) & 0xF];
    from_domain(out, DIM, PLANE4_SEED);
    const float s = q16_to_rms(rms);
    for (int d = 0; d < DIM; ++d) out[d] = (float)(bf16)(out[d] * s);
    if (rms_out) *rms_out = s;
}

/// Batch pack of `n` token rows of the K plane into `bo` (a KV BO described by
/// `lay`), starting at token `t0`. `rows` is token-major:
///   rows[(t - t0) * HEADS * DIM + h * DIM + d]
/// which is the bf16 staging row `DK = 4 * 256` read as floats.
/// OpenMP over tokens: rows are independent, so 8.4k x 4 heads packs in a
/// fraction of the time the old slot-expanding `to_packed` took.
inline void pack_plane(const plane4_layout& lay, const float* rows, int n,
                       uint32_t seed, const float* cb, uint8_t* bo,
                       int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const float* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            pack_row_k4(row + h * DIM, seed, cb,
                        lay.k_codes_at(bo, t, h), lay.k_rms_ptr(bo, t, h));
        }
    }
}

/// `pack_plane` for the V plane; the two planes are byte-identical formats.
inline void pack_plane_v(const plane4_layout& lay, const float* rows, int n,
                         uint32_t seed, const float* cb, uint8_t* bo,
                         int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const float* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            pack_row_v4(row + h * DIM, seed, cb,
                        lay.v_codes_at(bo, t, h), lay.v_rms_ptr(bo, t, h));
        }
    }
}

/// Batch unpack of `n` token rows of the K plane into token-major
/// `out[(t - t0) * HEADS * DIM + ...]`, bf16-valued floats (cf. unpack_row4).
inline void unpack_plane(const plane4_layout& lay, const uint8_t* bo, int n,
                         const float* cb, float* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        float* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            const uint8_t* codes = bo + lay.k_code_at(t) +
                                   (size_t)h * PLANE4_CODE_BYTES;
            unpack_row4(codes, load_rms16(bo + lay.k_rms_at(t, h)), cb,
                        row + h * DIM);
        }
    }
}

/// `unpack_plane` for the V plane.
inline void unpack_plane_v(const plane4_layout& lay, const uint8_t* bo, int n,
                           const float* cb, float* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        float* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            const uint8_t* codes = bo + lay.v_code_at(t) +
                                   (size_t)h * PLANE4_CODE_BYTES;
            unpack_row4(codes, load_rms16(bo + lay.v_rms_at(t, h)), cb,
                        row + h * DIM);
        }
    }
}

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__
