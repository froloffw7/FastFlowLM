// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file tq4/tq4_plane4.hpp
/// \brief Geometry-parameterised host codec for the 4-bit KV plane.
///
/// One KV BO per layer, two planes (K and V). Each plane is a sequence of
/// 16-key groups; a group holds `num_cols = kv_heads / heads_per_col` column
/// chunks, and every chunk is:
///
///     [keys_per_chunk][heads_per_col][head_dim/2 B codes] | rms
///     codes : 16 keys x 2 heads x 128 B = 4096 B   (head_dim = 256)
///     rms   : 2 heads x 16 keys x 4 B  = 128 B     (u16 in low half)
///     chunk : 4224 B; for kv_heads=4 two columns -> group 8448 B
///     plane : MAX_L * 528 B; K+V -> MAX_L * 1056 B/key (4.125 bit/elem)
///
/// With `kv_heads = 2` there is one column: chunk = group = 4224 B,
/// plane = MAX_L * 264 B, K+V = MAX_L * 528 B/key for head_dim = 256.
/// Both planes share the identical byte format. Head `h` belongs to column
/// `h / heads_per_col`; the code row of key `t` is
///
///     (t/16)*GROUP + (h/2)*CHUNK + (t%16)*(2*CODE_BYTES) + (h%2)*CODE_BYTES
///
/// and its RMS slot is
///
///     (t/16)*GROUP + (h/2)*CHUNK + CHUNK_CODE + (h%2)*64 + (t%16)*4.
///
/// The code of dimension `d` is byte `d/2`, low nibble = even `d`; the RMS is
/// `round(rms / (16/65535))` little-endian u16 in the 4-byte word slot.
/// `MAX_L` must be a multiple of `keys_per_chunk` (16).
#ifndef __FLM_TQ4_TQ4_PLANE4_HPP__
#define __FLM_TQ4_TQ4_PLANE4_HPP__

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

#include "tq4/tq4.hpp"

namespace flm::tq4 {

template <int DH_, int KV_HEADS_, int KEYS_PER_CHUNK_ = 16,
          int HEADS_PER_COL_ = 2>
struct plane4_layout {
    static constexpr int DH = DH_;
    static constexpr int HEADS = KV_HEADS_;
    static constexpr int KV_HEADS = KV_HEADS_;
    static constexpr int KEYS_PER_CHUNK = KEYS_PER_CHUNK_;
    static constexpr int CHUNK_KEYS_I = KEYS_PER_CHUNK_;
    static constexpr int HEADS_PER_COL_I = HEADS_PER_COL_;
    static constexpr int NUM_COLS = KV_HEADS_ / HEADS_PER_COL_;

    static_assert(DH_ > 0 && (DH_ % 2) == 0,
                  "plane4: head_dim must be a positive even number");
    static_assert(KV_HEADS_ > 0 &&
                      (KV_HEADS_ % HEADS_PER_COL_) == 0,
                  "plane4: kv_heads must be a multiple of heads_per_col");
    static_assert(HEADS_PER_COL_ > 0 && KEYS_PER_CHUNK_ > 0,
                  "plane4: invalid chunk geometry");

    static constexpr size_t CODE_BYTES = (size_t)DH / 2;
    static constexpr size_t HEADS_PER_COL = (size_t)HEADS_PER_COL_;
    static constexpr size_t CHUNK_KEYS = (size_t)KEYS_PER_CHUNK_;
    /// The rms slot is one 32-bit word per key and head, with the u16 in its
    /// low half: the byte-element DMA folds offsets/sizes/strides to 32-bit
    /// words, so every per-key offset and run must stay word-aligned.
    static constexpr size_t RMS_KEY_STRIDE = 4;
    static constexpr size_t RMS_HEAD_BYTES = CHUNK_KEYS * RMS_KEY_STRIDE;
    static constexpr size_t RMS_KEY_BYTES =
        HEADS_PER_COL * RMS_HEAD_BYTES;
    static constexpr size_t RMS_BLOCK_KEYS = CHUNK_KEYS;
    static constexpr size_t CHUNK_CODE_BYTES =
        CHUNK_KEYS * HEADS_PER_COL * CODE_BYTES;
    static constexpr size_t CHUNK_RMS_BYTES =
        HEADS_PER_COL * CHUNK_KEYS * RMS_KEY_STRIDE;
    static constexpr size_t CHUNK_BYTES =
        CHUNK_CODE_BYTES + CHUNK_RMS_BYTES;
    static constexpr size_t GROUP_BYTES = (size_t)NUM_COLS * CHUNK_BYTES;
    static constexpr size_t KEY_BYTES = GROUP_BYTES / CHUNK_KEYS;
    static constexpr size_t LAYER_KEY_BYTES = 2 * KEY_BYTES;

    size_t max_l = 0;    ///< plane height in keys (multiple of 16)
    size_t k_plane = 0;  ///< K plane, MAX_L * KEY_BYTES
    size_t v_plane = 0;  ///< V plane, MAX_L * KEY_BYTES
    size_t total = 0;    ///< MAX_L * LAYER_KEY_BYTES

    static plane4_layout build(size_t max_l) {
        // Hard error, not an assert: under NDEBUG a partial last group would
        // silently shorten the plane and every group stride would be wrong.
        if (max_l % CHUNK_KEYS != 0)
            throw std::invalid_argument(
                "plane4_layout: MAX_L must be a multiple of 16");
        plane4_layout l;
        l.max_l = max_l;
        l.k_plane = 0;
        l.v_plane = max_l * KEY_BYTES;
        l.total = l.v_plane + max_l * KEY_BYTES;
        return l;
    }

    /// MAX_L * (K+V bytes per key).
    size_t bytes() const { return total; }
    /// Bytes per key of one plane.
    static constexpr size_t key_bytes() { return KEY_BYTES; }
    /// Bytes per key of both planes (K+V).
    static constexpr size_t layer_key_bytes() { return LAYER_KEY_BYTES; }
    /// Head stride inside a column chunk (head_dim / 2 B).
    static constexpr size_t head_code_bytes() { return CODE_BYTES; }

    /// Where 16-key group `g` begins (GROUP_BYTES).
    size_t group_at(int t) const {
        return ((size_t)t / CHUNK_KEYS) * GROUP_BYTES;
    }
    /// Where column `col`'s chunk for the group holding `t0` begins.
    size_t k_chunk_at(int t0, int col) const {
        return k_plane + group_at(t0) + (size_t)col * CHUNK_BYTES;
    }
    size_t v_chunk_at(int t0, int col) const {
        return v_plane + group_at(t0) + (size_t)col * CHUNK_BYTES;
    }
    /// The column's rms block of that chunk.
    size_t k_rms_chunk_at(int t0, int col) const {
        return k_chunk_at(t0, col) + CHUNK_CODE_BYTES;
    }
    size_t v_rms_chunk_at(int t0, int col) const {
        return v_chunk_at(t0, col) + CHUNK_CODE_BYTES;
    }

    /// Where key `t`'s code row for head `h` begins.
    size_t k_code_at(int t, int h) const {
        return k_plane + group_at(t) +
               ((size_t)h / HEADS_PER_COL) * CHUNK_BYTES +
               ((size_t)t % CHUNK_KEYS) *
                   (HEADS_PER_COL * CODE_BYTES) +
               ((size_t)h % HEADS_PER_COL) * CODE_BYTES;
    }
    size_t v_code_at(int t, int h) const {
        return v_plane + group_at(t) +
               ((size_t)h / HEADS_PER_COL) * CHUNK_BYTES +
               ((size_t)t % CHUNK_KEYS) *
                   (HEADS_PER_COL * CODE_BYTES) +
               ((size_t)h % HEADS_PER_COL) * CODE_BYTES;
    }
    /// Where key `t`'s RMS (head `h`) 4-byte slot starts.
    size_t k_rms_at(int t, int h) const {
        return k_rms_chunk_at(t, (int)((size_t)h / HEADS_PER_COL)) +
               ((size_t)h % HEADS_PER_COL) * RMS_HEAD_BYTES +
               ((size_t)t % CHUNK_KEYS) * RMS_KEY_STRIDE;
    }
    size_t v_rms_at(int t, int h) const {
        return v_rms_chunk_at(t, (int)((size_t)h / HEADS_PER_COL)) +
               ((size_t)h % HEADS_PER_COL) * RMS_HEAD_BYTES +
               ((size_t)t % CHUNK_KEYS) * RMS_KEY_STRIDE;
    }

    /// Pointer forms: `codes` is a key's code row, `rms` its u16 slot.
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

/// A readable alias for the format description (same type as the layout).
template <int DH, int KV_HEADS, int KEYS_PER_CHUNK = 16,
          int HEADS_PER_COL = 2>
using plane4_format =
    plane4_layout<DH, KV_HEADS, KEYS_PER_CHUNK, HEADS_PER_COL>;

/// Pack one K head vector (`DH` floats) into `DH/2` B of codes plus the u16
/// RMS slot. Returns the raw RMS (before quantisation).
template <int DH>
inline float pack_row_k4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes, uint16_t* rms_slot) {
    const float rms = pack(v, DH, 4, seed, cb, codes);
    *rms_slot = rms_to_q16(rms);
    return rms;
}

/// Pack one V head vector: the format is identical to K.
template <int DH>
inline float pack_row_v4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes, uint16_t* rms_slot) {
    return pack_row_k4<DH>(v, seed, cb, codes, rms_slot);
}

/// Dequantise one head back to bf16-valued floats: codes -> centroids, inverse
/// rotation, multiply by the 16-bit RMS, round to bf16.
template <int DH>
inline void unpack_row4(const uint8_t* codes, uint16_t rms, const float* cb,
                        float* out, float* rms_out = nullptr) {
    for (int d = 0; d < DH; ++d)
        out[d] = cb[(codes[d >> 1] >> (4 * (d & 1))) & 0xF];
    from_domain(out, DH, SEED);
    const float s = q16_to_rms(rms);
    for (int d = 0; d < DH; ++d)
        out[d] = bf16_bits_to_float(float_to_bf16_bits(out[d] * s));
    if (rms_out) *rms_out = s;
}

/// Batch pack of `n` token rows of the K plane into `bo` (a KV BO described by
/// `lay`), starting at token `t0`. `rows` is token-major:
///   rows[(t - t0) * HEADS * DH + h * DH + d]
template <typename Layout>
inline void pack_plane(const Layout& lay, const float* rows, int n,
                       uint32_t seed, const float* cb, uint8_t* bo,
                       int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            pack_row_k4<Layout::DH>(row + h * Layout::DH, seed, cb,
                                    lay.k_codes_at(bo, t, h),
                                    lay.k_rms_ptr(bo, t, h));
        }
    }
}

/// `pack_plane` for the V plane; the two planes are byte-identical formats.
template <typename Layout>
inline void pack_plane_v(const Layout& lay, const float* rows, int n,
                         uint32_t seed, const float* cb, uint8_t* bo,
                         int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            pack_row_v4<Layout::DH>(row + h * Layout::DH, seed, cb,
                                    lay.v_codes_at(bo, t, h),
                                    lay.v_rms_ptr(bo, t, h));
        }
    }
}

/// Batch unpack of `n` token rows of the K plane into token-major
/// `out[(t - t0) * HEADS * DH + ...]`, bf16-valued floats.
template <typename Layout>
inline void unpack_plane(const Layout& lay, const uint8_t* bo, int n,
                         const float* cb, float* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            unpack_row4<Layout::DH>(bo + lay.k_code_at(t, h),
                                    load_rms16(bo + lay.k_rms_at(t, h)), cb,
                                    row + h * Layout::DH);
        }
    }
}

/// `unpack_plane` for the V plane.
template <typename Layout>
inline void unpack_plane_v(const Layout& lay, const uint8_t* bo, int n,
                           const float* cb, float* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        float* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            unpack_row4<Layout::DH>(bo + lay.v_code_at(t, h),
                                    load_rms16(bo + lay.v_rms_at(t, h)), cb,
                                    row + h * Layout::DH);
        }
    }
}

// ==========================================================================
// bf16-plane variants: the engine's staging plane holds bf16 rows with the
// same token-major geometry; converting it is what npu_attn_layer's
// to_packed()/to_bf16() do. Rows are `[t - t0][HEADS * DH]` raw bf16 bits.
// ==========================================================================

/// `pack_plane` from bf16 rows instead of float rows (K plane).
template <typename Layout>
inline void pack_plane_bf16(const Layout& lay, const uint16_t* rows, int n,
                            uint32_t seed, const float* cb, uint8_t* bo,
                            int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const uint16_t* row = rows +
            (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            float vv[Layout::DH];
            for (int c = 0; c < Layout::DH; ++c)
                vv[c] = bf16_bits_to_float(row[(size_t)h * Layout::DH + c]);
            pack_row_k4<Layout::DH>(vv, seed, cb, lay.k_codes_at(bo, t, h),
                                    lay.k_rms_ptr(bo, t, h));
        }
    }
}

/// `pack_plane_bf16` for the V plane.
template <typename Layout>
inline void pack_plane_v_bf16(const Layout& lay, const uint16_t* rows, int n,
                              uint32_t seed, const float* cb, uint8_t* bo,
                              int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        const uint16_t* row = rows +
            (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            float vv[Layout::DH];
            for (int c = 0; c < Layout::DH; ++c)
                vv[c] = bf16_bits_to_float(row[(size_t)h * Layout::DH + c]);
            pack_row_v4<Layout::DH>(vv, seed, cb, lay.v_codes_at(bo, t, h),
                                    lay.v_rms_ptr(bo, t, h));
        }
    }
}

/// `unpack_plane` into bf16 rows (K plane).
template <typename Layout>
inline void unpack_plane_bf16(const Layout& lay, const uint8_t* bo, int n,
                              const float* cb, uint16_t* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        uint16_t* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            float vv[Layout::DH];
            unpack_row4<Layout::DH>(bo + lay.k_code_at(t, h),
                                    load_rms16(bo + lay.k_rms_at(t, h)), cb,
                                    vv);
            for (int c = 0; c < Layout::DH; ++c)
                row[(size_t)h * Layout::DH + c] = float_to_bf16_bits(vv[c]);
        }
    }
}

/// `unpack_plane_bf16` for the V plane.
template <typename Layout>
inline void unpack_plane_v_bf16(const Layout& lay, const uint8_t* bo, int n,
                                const float* cb, uint16_t* rows, int t0 = 0) {
    assert(n >= 0 && t0 >= 0 && (size_t)(t0 + n) <= lay.max_l);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < n; ++r) {
        const int t = t0 + r;
        uint16_t* row = rows + (size_t)r * (Layout::HEADS * Layout::DH);
        for (int h = 0; h < Layout::HEADS; ++h) {
            float vv[Layout::DH];
            unpack_row4<Layout::DH>(bo + lay.v_code_at(t, h),
                                    load_rms16(bo + lay.v_rms_at(t, h)), cb,
                                    vv);
            for (int c = 0; c < Layout::DH; ++c)
                row[(size_t)h * Layout::DH + c] = float_to_bf16_bits(vv[c]);
        }
    }
}

} // namespace flm::tq4

#endif // __FLM_TQ4_TQ4_PLANE4_HPP__
