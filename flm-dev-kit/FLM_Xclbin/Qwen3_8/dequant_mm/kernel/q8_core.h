// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

#ifndef __Q8_CORE_H__
#define __Q8_CORE_H__
#include "aie_kernel_utils.h"
#include "common.hpp"

/// @brief Dequantize one Q8NX weight block into the bf16 mmul B tile.
///
/// q8nx block (FLM_Q4NX_Converter `_pack_q8nx`, 8704 B per 32x256):
///     scales  bf16 [QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE][QXNX_ROW_BLOCK_SIZE]  (512 B)
///     codes   int8 [QXNX_COL_BLOCK_SIZE][QXNX_ROW_BLOCK_SIZE]                     (8192 B)
///
/// w = code * scale; the scale is per 32-column group and per row.  The block is
/// column major, exactly like the q4_k block, and the two cores of a row pair
/// split it by row half (`row` = 0 or CORE_ROWS) and write the same
/// [n/8][k/8][k%8][n%8] B tile the q4_k core produces.  This mirrors
/// `_Q4_K_bf16` line for line; only the weight unpack and the metadata differ:
/// 128 int8 (two 512-bit loads) replace 128 nibbles, and the per-group metadata
/// is a bf16 scale with a zero min instead of uint8 scale/min times S/M.
///
/// @param w16_buffer  bf16 output, mmul B tile
/// @param qw_buffer   the packed q8nx block
/// @param row         first row this core owns; it writes CORE_ROWS of them
void _Q8_K_bf16(
    bf16* w16_buffer,
    uint8* qw_buffer,
    int row
) {
    static constexpr int CORE_ROWS      = QXNX_ROW_BLOCK_SIZE / 2;
    static constexpr int MM_BLK         = 8;
    static constexpr int LANES          = MM_BLK * MM_BLK;
    static constexpr int TILES_PER_GROUP = GGML_GROUP_SIZE / MM_BLK;
    static constexpr int SCALE_BYTES    = (QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE)
                                        * QXNX_ROW_BLOCK_SIZE * (int)sizeof(bf16);

    static_assert(PARALLEL_ROWS == QXNX_ROW_BLOCK_SIZE);
    static_assert(CORE_ROWS == 2 * MM_BLK);
    static_assert(SCALE_BYTES == 512);

    const bf16* it_scale = (const bf16*)qw_buffer;               // [8][32]
    const int8* it_q     = (const int8*)(qw_buffer + SCALE_BYTES); // [256][32]

    const bool upper_half = (row >= CORE_ROWS);

    bf16* w_ptr_iter_0 = w16_buffer + row * QXNX_COL_BLOCK_SIZE;
    bf16* w_ptr_iter_1 = w16_buffer + (row + MM_BLK) * QXNX_COL_BLOCK_SIZE;

    // One tile covers 8 columns: 4 columns x 32 rows per 128-byte load, two
    // 512-bit loads of int8.  Same unzip as _Q4_K_bf16: first the row pair's
    // halves, then this core's half into its low/high n block.
    auto load_cols = [&]() {
        aie::vector<int8, 64> a = aie::load_v<64>(it_q); it_q += 64;
        aie::vector<int8, 64> b = aie::load_v<64>(it_q); it_q += 64;
        aie::vector<int8, 128> q_raw = aie::concat(a, b);
        aie::vector<bf16, 128> d = aie::to_float<bf16>(q_raw, 0);

        auto halves = aie::interleave_unzip(d.template extract<64>(0),
                                            d.template extract<64>(1),
                                            CORE_ROWS);
        aie::vector<bf16, 64> mine = upper_half ? halves.second : halves.first;
        return aie::interleave_unzip(mine.template extract<32>(0),
                                     mine.template extract<32>(1),
                                     MM_BLK);
    };

    auto splat_rows = [](aie::vector<bf16, CORE_ROWS> v) {
        aie::vector<bf16, 2 * CORE_ROWS> v32 = aie::concat(v, v);
        aie::vector<bf16, LANES> v64 = aie::concat(v32, v32);
        return aie::interleave_unzip(v64, v64, MM_BLK);
    };

    for (int g = 0; g < QXNX_COL_BLOCK_SIZE / GGML_GROUP_SIZE; g++) {
        aie::vector<bf16, CORE_ROWS> a_scales =
            aie::load_v<CORE_ROWS>(it_scale + g * QXNX_ROW_BLOCK_SIZE + row);
        auto scale_vec = splat_rows(a_scales);

        aie::accum<accfloat, LANES> base_lo;
        aie::accum<accfloat, LANES> base_hi;
        base_lo.from_vector(aie::zeros<bf16, LANES>());
        base_hi.from_vector(aie::zeros<bf16, LANES>());
        const aie::vector<bf16, LANES>& scale_lo = scale_vec.first;
        const aie::vector<bf16, LANES>& scale_hi = scale_vec.second;

        AIE_PREPARE_FOR_PIPELINING
        AIE_LOOP_RANGE( TILES_PER_GROUP, TILES_PER_GROUP )
        for (int tile = 0; tile < TILES_PER_GROUP; tile++) {
            auto qa = load_cols();
            auto qb = load_cols();
            aie::vector<bf16, LANES> lo = aie::concat(qa.first,  qb.first);
            aie::vector<bf16, LANES> hi = aie::concat(qa.second, qb.second);

            aie::store_v(w_ptr_iter_0, aie::mac(base_lo, lo, scale_lo).to_vector<bf16>());
            aie::store_v(w_ptr_iter_1, aie::mac(base_hi, hi, scale_hi).to_vector<bf16>());
            w_ptr_iter_0 += LANES;
            w_ptr_iter_1 += LANES;
        }
    }
}

#endif // __Q8_CORE_H__
