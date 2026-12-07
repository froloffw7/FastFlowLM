// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4_plane.hpp
/// \brief Packed 4-bit KV plane: the layout the attention BDs will stream.
///
/// One key row is 136 bytes, a multiple of 8 because an AIE DMA descriptor
/// whose inner dimension is not 8-byte aligned never completes (measured:
/// 646-byte rows hung the shim->CT BD; 648 worked):
///
///   [0..128)   4-bit indices, 2 per byte, little nibble first
///   [128..132) the vector's RMS as f32
///   [132..136) pad
///
/// A 16-key payload block is therefore 16 x 136 = 2176 B, which replaces the
/// 8 KiB bf16 chunk the `in` BD sends today -- the same BD, 3.76x fewer bytes,
/// and the CT's two `in` buffers drop from 16 KiB to ~4.3 KiB, which is what
/// makes room for the 8 KiB dequantisation scratch.
///
/// Rows are token-major, KV heads side by side inside a row, exactly as the
/// bf16 plane is today; each (token, kv head) pair contributes one 136-byte
/// row.
#ifndef __QWEN3_8MTP_NPU_TQ4_PLANE_HPP__
#define __QWEN3_8MTP_NPU_TQ4_PLANE_HPP__

#include <cstdint>
#include <cstring>

#include "typedef.hpp"
#include "verify/npu/tq4.hpp"

namespace qwen38::tq4 {

constexpr int ROW_BYTES = 136;   ///< 128 packed + 4 rms + 4 pad
constexpr int PACKED_BYTES = DIM / 2;
constexpr int RMS_OFF = PACKED_BYTES;
constexpr int ROW_PAD = ROW_BYTES - PACKED_BYTES - 4;

/// Pack one vector into `row` (ROW_BYTES), RMS in the header.
inline float pack_row(const float* v, uint32_t seed, const float* cb, uint8_t* row) {
    std::memset(row, 0, ROW_BYTES);
    const float rms = pack(v, DIM, 4, seed, cb, row);
    std::memcpy(row + RMS_OFF, &rms, sizeof(rms));
    return rms;
}

/// RMS stored in `row`.
inline float row_rms(const uint8_t* row) {
    float rms;
    std::memcpy(&rms, row + RMS_OFF, sizeof(rms));
    return rms;
}

/// Pack a whole plane: `keys` rows of DIM, one output row each.
inline void pack_plane(const float* v, int keys, uint32_t seed, const float* cb, uint8_t* out) {
    for (int t = 0; t < keys; t++)
        pack_row(v + (size_t)t * DIM, seed, cb, out + (size_t)t * ROW_BYTES);
}

/// One packed row back to centroids (rotated domain), plus its RMS.
inline void unpack_row(const uint8_t* row, const float* cb, float* out, float* rms) {
    unpack(row, DIM, 4, cb, out);
    if (rms) *rms = row_rms(row);
}

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_PLANE_HPP__
