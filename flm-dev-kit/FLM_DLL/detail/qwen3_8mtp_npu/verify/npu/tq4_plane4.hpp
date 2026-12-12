// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4_plane4.hpp
/// \brief The true 4-bit KV plane (M2/M3): 128 B of Lloyd-Max codes plus a
///        16-bit RMS per head and key, 1040 B per key for the whole cache.
///
/// This is the host side of `TQ4_4BIT_PLAN.md` §2.1, with one geometry change
/// the M3 engine integration forced (Fix A, see M3_PLANE4_ENGINE_REPORT.md §5):
/// the four separate regions cannot be replayed through the production
/// attention shim, which has two MM2S channels per column and needs four
/// streams (K codes, V codes, K rms, V rms).  Interleaving the rms into its own
/// column's 16-key chunk makes each chunk **one contiguous read**, so codes and
/// rms share a channel by construction.
///
/// One KV BO per layer, two planes.  A plane is a sequence of 16-key groups;
/// each group holds the two columns' chunk blocks:
///
///     group g = t / 16,  r = t % 16
///     [g] col 0: 16 keys x 2 heads x 128 B codes (4096 B) | 2 heads x 16 keys x u32 (128 B)
///     [g] col 1: same
///     group = 2 * 4160 = 8320 B
///
///     K plane: (MAX_L/16) * 8448 B = MAX_L * 528 B
///     V plane: MAX_L * 528 B
///     total  : MAX_L * 1056 B          (the old bf16 plane is MAX_L * 4096 B)
///
/// Addressing, with `col = h / 2` (heads 2c and 2c+1 belong to column c):
///
///     k_chunk_at(t0, col)  = (t0/16)*8320 + col*4160           (t0 chunk-aligned)
///     k_rms_chunk_at(t0,col)= k_chunk_at(t0, col) + 4096
///     k_code_at(t, h)      = (t/16)*8448 + (h/2)*4224 + (t%16)*256 + (h%2)*128
///     k_rms_at(t, h)       = (t/16)*8448 + (h/2)*4224 + 4096
///                            + (h%2)*64 + (t%16)*4     (u16 in the low half)
///
/// and the same relative addresses past `v_plane` for V.  A chunk read is
/// `4224 B` at `(t0/16)*8448 + col*4224`: 4096 B of codes followed by the
/// column's 128 B rms, which the memtile splits with two BDs.
///
/// Code of key `t`, head `h`, dimension `d` (0..255):
///   byte in the head's 128-B row = d/2; low nibble = even d, high = odd d
///   value = index into the same 16-entry `tq4_cb` Lloyd-Max table as K
/// The RMS is the little-endian u16 at `rms_at(t, h)`, stored as
/// `round(rms / (16/65535))`: 16 bits covering [0, 16], 16x finer than the
/// 12-bit field in the old 16-bit slot.
///
/// **MAX_L must be a multiple of 16** (RMS_BLOCK_KEYS): a partial last group
/// would make the plane's last block short and every group-size assumption in
/// the replay (8320 B) false. `attn_layout::build` already guarantees a
/// multiple of PREFILL_CHUNK == 128; `plane4_layout::build` rejects any other
/// height with `std::invalid_argument`.
///
/// The encoded byte order and the u16 are little-endian: both are what an x86
/// or AArch64 LE host writes with a plain `memcpy`, and what the NPU reads.
#ifndef __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__
#define __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

#include "typedef.hpp"
#include "verify/npu/tq4.hpp"

namespace qwen38::tq4 {

/// Same rotation seed as the kernel and `attn_layer.hpp`'s `tq4_seed`.
inline constexpr uint32_t PLANE4_SEED = 0x1234u;

inline constexpr int PLANE4_HEADS = 4;            ///< KV heads per layer
inline constexpr int PLANE4_DH = DIM;             ///< head dim (256)
inline constexpr size_t PLANE4_CODE_BYTES = DIM / 2;                  ///< 128
inline constexpr size_t PLANE4_HEADS_PER_COL = 2;
inline constexpr size_t PLANE4_CHUNK_KEYS = 16;                       ///< [t/16]
/// **The rms slot is one 32-bit word per key and head**, with the u16 in its
/// low half.  The VPU's byte-element DMA folds offsets, sizes and strides to
/// 32-bit words (`npu_dma_memcpy_nd` shifts by 2), so a ragged append starting
/// at an odd key cannot address a 2-byte slot: the offset would be truncated
/// and the run shortened.  A 4-byte slot makes every per-key offset and every
/// 8-row run word-aligned.  Cost: 1056 B/key instead of 1040 (4.125 bit).
inline constexpr size_t PLANE4_RMS_KEY_STRIDE = 4;                    ///< bytes per key/head
inline constexpr size_t PLANE4_RMS_HEAD_BYTES =
    PLANE4_CHUNK_KEYS * PLANE4_RMS_KEY_STRIDE;                        ///< 64 (one head, 16 keys)
inline constexpr size_t PLANE4_RMS_KEY_BYTES =
    PLANE4_HEADS_PER_COL * PLANE4_RMS_HEAD_BYTES;                     ///< 128 (2 heads, 16 keys)
inline constexpr size_t PLANE4_RMS_BLOCK_BYTES = PLANE4_RMS_KEY_BYTES;

/// One column's 16-key chunk: 16 keys x 2 heads x 128 B of codes.
inline constexpr size_t PLANE4_CHUNK_CODE_BYTES =
    PLANE4_CHUNK_KEYS * PLANE4_HEADS_PER_COL * PLANE4_CODE_BYTES;     ///< 4096
/// One column's 16-key chunk rms: 2 heads x 16 keys x u16.
inline constexpr size_t PLANE4_CHUNK_RMS_BYTES =
    PLANE4_HEADS_PER_COL * PLANE4_CHUNK_KEYS * PLANE4_RMS_KEY_STRIDE;  ///< 128
/// Stride from one head's rms row to the next inside a chunk (16 keys x u16).
inline constexpr size_t PLANE4_RMS_HEAD_STRIDE =
    PLANE4_CHUNK_KEYS * sizeof(uint16_t);                             ///< 32
/// One column's whole chunk, the unit the shim reads and the memtile splits.
inline constexpr size_t PLANE4_CHUNK_BYTES =
    PLANE4_CHUNK_CODE_BYTES + PLANE4_CHUNK_RMS_BYTES;                 ///< 4224
/// Both columns' chunks, i.e. one 16-key group of the plane.
inline constexpr size_t PLANE4_GROUP_BYTES = 2 * PLANE4_CHUNK_BYTES;  ///< 8448
/// Bytes per key of the whole plane: 8320 / 16 = 520.
inline constexpr size_t PLANE4_KEY_BYTES =
    PLANE4_GROUP_BYTES / PLANE4_CHUNK_KEYS;                           ///< 528
static_assert(PLANE4_KEY_BYTES == 528, "4-bit plane must be 528 B/key/plane");
static_assert(2 * PLANE4_KEY_BYTES == 1056, "4-bit plane must be 1056 B/key");
inline constexpr float PLANE4_RMS_STEP = 16.0f / 65535.0f;

/// Byte offsets of the two planes of one layer's KV BO.
/// `build()` fills them; the accessors are the only place the arithmetic is
/// written, exactly like `attn_layout::k_code_at` on the engine side.
struct plane4_layout {
    size_t max_l = 0;    ///< plane height in keys (multiple of 16)
    size_t k_plane = 0;  ///< K plane, MAX_L * 520 B
    size_t v_plane = 0;  ///< V plane, MAX_L * 520 B
    size_t total = 0;    ///< MAX_L * 1040 B

    static constexpr int HEADS = PLANE4_HEADS;
    static constexpr int DH = PLANE4_DH;
    static constexpr size_t CODE_BYTES = PLANE4_CODE_BYTES;
    static constexpr size_t RMS_KEY_BYTES = PLANE4_RMS_KEY_BYTES;
    static constexpr size_t RMS_KEY_STRIDE = PLANE4_RMS_KEY_STRIDE;
    static constexpr size_t RMS_HEAD_BYTES = PLANE4_RMS_HEAD_BYTES;
    static constexpr size_t RMS_BLOCK_KEYS = PLANE4_CHUNK_KEYS;
    static constexpr size_t GROUP_BYTES = PLANE4_GROUP_BYTES;
    static constexpr size_t CHUNK_BYTES = PLANE4_CHUNK_BYTES;

    static plane4_layout build(size_t max_l) {
        // Hard error, not an assert: under NDEBUG a partial last group would
        // silently shorten the plane and every 8320-B stride would be wrong.
        if (max_l % PLANE4_CHUNK_KEYS != 0)
            throw std::invalid_argument(
                "plane4_layout: MAX_L must be a multiple of 16");
        plane4_layout l;
        l.max_l = max_l;
        l.k_plane = 0;
        l.v_plane = max_l * PLANE4_KEY_BYTES;
        l.total = l.v_plane + max_l * PLANE4_KEY_BYTES;
        return l;
    }

    /// MAX_L * 1040.
    size_t bytes() const { return total; }
    /// Bytes per key of one plane (520).
    static constexpr size_t key_bytes() { return PLANE4_KEY_BYTES; }
    /// Head stride inside a column chunk (128 B).
    static constexpr size_t head_code_bytes() { return PLANE4_CODE_BYTES; }

    /// Where 16-key group `g` begins (8320 B).
    size_t group_at(int t) const {
        return ((size_t)t / PLANE4_CHUNK_KEYS) * PLANE4_GROUP_BYTES;
    }
    /// Where column `col`'s chunk for the group holding `t0` begins.  `t0` is
    /// any key of the group; the replay's addresses are always chunk-aligned.
    size_t k_chunk_at(int t0, int col) const {
        return k_plane + group_at(t0) + (size_t)col * PLANE4_CHUNK_BYTES;
    }
    size_t v_chunk_at(int t0, int col) const {
        return v_plane + group_at(t0) + (size_t)col * PLANE4_CHUNK_BYTES;
    }
    /// The column's 64-B rms block of that chunk.
    size_t k_rms_chunk_at(int t0, int col) const {
        return k_chunk_at(t0, col) + PLANE4_CHUNK_CODE_BYTES;
    }
    size_t v_rms_chunk_at(int t0, int col) const {
        return v_chunk_at(t0, col) + PLANE4_CHUNK_CODE_BYTES;
    }

    /// Where key `t`'s 128-B code row for head `h` begins:
    /// `(t/16)*8320 + (h/2)*4160 + (t%16)*256 + (h%2)*128`.
    size_t k_code_at(int t, int h) const {
        return k_plane + group_at(t) +
               ((size_t)h / PLANE4_HEADS_PER_COL) * PLANE4_CHUNK_BYTES +
               ((size_t)t % PLANE4_CHUNK_KEYS) *
                   (PLANE4_HEADS_PER_COL * PLANE4_CODE_BYTES) +
               ((size_t)h % PLANE4_HEADS_PER_COL) * PLANE4_CODE_BYTES;
    }
    size_t v_code_at(int t, int h) const {
        return v_plane + group_at(t) +
               ((size_t)h / PLANE4_HEADS_PER_COL) * PLANE4_CHUNK_BYTES +
               ((size_t)t % PLANE4_CHUNK_KEYS) *
                   (PLANE4_HEADS_PER_COL * PLANE4_CODE_BYTES) +
               ((size_t)h % PLANE4_HEADS_PER_COL) * PLANE4_CODE_BYTES;
    }
    /// Where key `t`'s RMS (head `h`) 4-byte slot starts:
    /// `group + (h/2)*4224 + 4096 + (h%2)*64 + (t%16)*4`.
    size_t k_rms_at(int t, int h) const {
        return k_rms_chunk_at(t, (int)((size_t)h / PLANE4_HEADS_PER_COL)) +
               ((size_t)h % PLANE4_HEADS_PER_COL) * PLANE4_RMS_HEAD_BYTES +
               ((size_t)t % PLANE4_CHUNK_KEYS) * PLANE4_RMS_KEY_STRIDE;
    }
    size_t v_rms_at(int t, int h) const {
        return v_rms_chunk_at(t, (int)((size_t)h / PLANE4_HEADS_PER_COL)) +
               ((size_t)h % PLANE4_HEADS_PER_COL) * PLANE4_RMS_HEAD_BYTES +
               ((size_t)t % PLANE4_CHUNK_KEYS) * PLANE4_RMS_KEY_STRIDE;
    }

    /// Pointer forms: `codes` is a key's 128-B code row, `rms` its u16 slot.
    uint8_t* k_codes_at(uint8_t* bo, int t, int h) const {
        return bo + k_code_at(t, h);
    }
    uint8_t* v_codes_at(uint8_t* bo, int t, int h) const {
        return bo + v_code_at(t, h);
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
    // Debug-only scale for the host prefill pack; the device rope keeps the
    // production value unless the same env is built into the kernel.
    if (const char* e = std::getenv("FLM_PLANE4_HOST_RMS_SCALE"))
        rms *= std::strtof(e, nullptr);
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
            unpack_row4(bo + lay.k_code_at(t, h),
                        load_rms16(bo + lay.k_rms_at(t, h)), cb,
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
            unpack_row4(bo + lay.v_code_at(t, h),
                        load_rms16(bo + lay.v_rms_at(t, h)), cb,
                        row + h * DIM);
        }
    }
}

// ==========================================================================
// bf16-plane variants: the engine's staging plane holds bf16 rows with the
// same token-major geometry, and compressing/decompressing it is what
// npu_attn_layer::to_packed()/to_bf16() do.  Rows are `[t - t0][HEADS * DIM]`
// of raw bf16 bits (`uint16_t`, the engine's `bf16` representation).
// ==========================================================================

/// bf16 bit pattern -> float.  The staging rows are raw `uint16_t` because
/// `bf16` is a class with a private raw_bits_ in this tree; a shift is the
/// widening the kernel's `to_float` does.
inline float bf16_bits_to_float(uint16_t bits) {
    const uint32_t u = (uint32_t)bits << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

/// float -> bf16 bit pattern, round-to-nearest-even (the engine's `(bf16)`).
inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

/// `pack_plane` from bf16 rows instead of float rows.
inline void pack_plane_bf16(const plane4_layout& lay, const uint16_t* rows,
                            int n, uint32_t seed, const float* cb, uint8_t* bo,
                            int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const uint16_t* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            float vv[DIM];
            for (int c = 0; c < DIM; ++c)
                vv[c] = bf16_bits_to_float(row[(size_t)h * DIM + c]);
            pack_row_k4(vv, seed, cb, lay.k_codes_at(bo, t, h),
                        lay.k_rms_ptr(bo, t, h));
        }
    }
}

/// `pack_plane_bf16` for the V plane.
inline void pack_plane_v_bf16(const plane4_layout& lay, const uint16_t* rows,
                              int n, uint32_t seed, const float* cb,
                              uint8_t* bo, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const uint16_t* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            float vv[DIM];
            for (int c = 0; c < DIM; ++c)
                vv[c] = bf16_bits_to_float(row[(size_t)h * DIM + c]);
            pack_row_v4(vv, seed, cb, lay.v_codes_at(bo, t, h),
                        lay.v_rms_ptr(bo, t, h));
        }
    }
}

/// `unpack_plane` into bf16 rows.
inline void unpack_plane_bf16(const plane4_layout& lay, const uint8_t* bo,
                              int n, const float* cb, uint16_t* rows,
                              int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        uint16_t* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            float vv[DIM];
            unpack_row4(bo + lay.k_code_at(t, h),
                        load_rms16(bo + lay.k_rms_at(t, h)), cb, vv);
            for (int c = 0; c < DIM; ++c)
                row[(size_t)h * DIM + c] = float_to_bf16_bits(vv[c]);
        }
    }
}

/// `unpack_plane_bf16` for the V plane.
inline void unpack_plane_v_bf16(const plane4_layout& lay, const uint8_t* bo,
                                int n, const float* cb, uint16_t* rows,
                                int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        uint16_t* row = rows + (size_t)r * (PLANE4_HEADS * DIM);
        for (int h = 0; h < PLANE4_HEADS; ++h) {
            float vv[DIM];
            unpack_row4(bo + lay.v_code_at(t, h),
                        load_rms16(bo + lay.v_rms_at(t, h)), cb, vv);
            for (int c = 0; c < DIM; ++c)
                row[(size_t)h * DIM + c] = float_to_bf16_bits(vv[c]);
        }
    }
}

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__
