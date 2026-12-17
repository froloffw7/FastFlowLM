// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file verify/npu/tq4_plane4.hpp
/// \brief Qwen3.8 adapter for the shared 4-bit KV plane codec.
///
/// The parameterised format/layout and pack/unpack implementation live in
/// `tq4/tq4_plane4.hpp`. Qwen3.8 is the `head_dim=256, kv_heads=4` geometry:
/// two 2-head columns per 16-key group, 4224 B/chunk, 8448 B/group,
/// 528 B/key/plane, 1056 B/key for K+V (4.125 bit/element). The rms slot is a
/// 4-byte word with the u16 in its low half so every per-key offset and
/// ragged run stays word-aligned for the byte-element DMA.
#ifndef __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__
#define __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__

#include <cstddef>
#include <cstdint>

#include "typedef.hpp"
#include "verify/npu/tq4.hpp"
#include "tq4/tq4_plane4.hpp"

namespace qwen38::tq4 {

using plane4_layout = ::flm::tq4::plane4_layout<256, 4>;
using plane4_format = ::flm::tq4::plane4_format<256, 4>;

/// Same rotation seed as the kernel and `attn_layer.hpp`'s `tq4_seed`.
inline constexpr uint32_t PLANE4_SEED = ::flm::tq4::SEED;

inline constexpr int PLANE4_HEADS = plane4_layout::HEADS;
inline constexpr int PLANE4_DH = plane4_layout::DH;
inline constexpr size_t PLANE4_CODE_BYTES = plane4_layout::CODE_BYTES;
inline constexpr size_t PLANE4_HEADS_PER_COL =
    plane4_layout::HEADS_PER_COL;
inline constexpr size_t PLANE4_CHUNK_KEYS = plane4_layout::CHUNK_KEYS;
inline constexpr size_t PLANE4_RMS_KEY_STRIDE =
    plane4_layout::RMS_KEY_STRIDE;
inline constexpr size_t PLANE4_RMS_HEAD_BYTES =
    plane4_layout::RMS_HEAD_BYTES;
inline constexpr size_t PLANE4_RMS_KEY_BYTES = plane4_layout::RMS_KEY_BYTES;
inline constexpr size_t PLANE4_RMS_BLOCK_BYTES =
    plane4_layout::RMS_KEY_BYTES;
inline constexpr size_t PLANE4_CHUNK_CODE_BYTES =
    plane4_layout::CHUNK_CODE_BYTES;
inline constexpr size_t PLANE4_CHUNK_RMS_BYTES =
    plane4_layout::CHUNK_RMS_BYTES;
inline constexpr size_t PLANE4_CHUNK_BYTES = plane4_layout::CHUNK_BYTES;
inline constexpr size_t PLANE4_GROUP_BYTES = plane4_layout::GROUP_BYTES;
inline constexpr size_t PLANE4_KEY_BYTES = plane4_layout::KEY_BYTES;
inline constexpr float PLANE4_RMS_STEP = ::flm::tq4::RMS_STEP;

static_assert(PLANE4_KEY_BYTES == 528, "4-bit plane must be 528 B/key/plane");
static_assert(2 * PLANE4_KEY_BYTES == 1056, "4-bit plane must be 1056 B/key");

// Qwen3.8's 256-dimension row codec wrappers over the shared template.
inline float pack_row_k4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes128, uint16_t* rms_slot) {
    return ::flm::tq4::pack_row_k4<256>(v, seed, cb, codes128, rms_slot);
}
inline float pack_row_v4(const float* v, uint32_t seed, const float* cb,
                         uint8_t* codes128, uint16_t* rms_slot) {
    return ::flm::tq4::pack_row_v4<256>(v, seed, cb, codes128, rms_slot);
}
inline void unpack_row4(const uint8_t* codes128, uint16_t rms, const float* cb,
                        float* out, float* rms_out = nullptr) {
    ::flm::tq4::unpack_row4<256>(codes128, rms, cb, out, rms_out);
}

using ::flm::tq4::pack_plane;
using ::flm::tq4::pack_plane_v;
using ::flm::tq4::unpack_plane;
using ::flm::tq4::unpack_plane_v;
using ::flm::tq4::pack_plane_bf16;
using ::flm::tq4::pack_plane_v_bf16;
using ::flm::tq4::unpack_plane_bf16;
using ::flm::tq4::unpack_plane_v_bf16;

} // namespace qwen38::tq4

#endif // __QWEN3_8MTP_NPU_TQ4_PLANE4_HPP__
