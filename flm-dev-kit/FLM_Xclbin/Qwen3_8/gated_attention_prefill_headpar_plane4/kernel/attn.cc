// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>
#include "tq4_aie.h"
#include "attn_kernel.h"

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int code_prod_lock = 2;
constexpr int code_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;
constexpr int rms_prod_lock = 6;
constexpr int rms_cons_lock = 7;

extern "C" {
    /// Head-parallel plane4 attention core for one 8-row verify batch.
    ///
    /// Same floorplan, q/o path and 128-key online-softmax loop as the bf16
    /// headpar core; K and V arrive as 16-key plane4 chunks. Each chunk
    /// carries both KV heads of the plane4 column: the DMA transposed the
    /// 4096 B of codes into [head][db16][key16][8 B] and the 128 B of RMS
    /// into [head][key16][u32]. `head_base + sp` selects the KV head this
    /// sub-pass walks.
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict q,
        int8_t *__restrict code_ping,
        int8_t *__restrict code_pong,
        int8_t *__restrict rms_ping,
        int8_t *__restrict rms_pong,
        bf16 *__restrict scratch,
        bf16 * s,
        bf16 * m,
        float * y,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer,
        int * L_valid_buffer,
        const int row,
        const int nsub,
        const int active_mask,
        const int head_base,
        int16_t * lut_ab,
        int16_t * lut_cd
    ){
        tq4aie::init_lut((uint16_t*)lut_ab, (uint16_t*)lut_cd);

        // Peano's CDO loader does not zero .bss; keep ping/pong selectors in .data.
#if !defined(__chess__)
        __attribute__((section(".data")))
#endif
        static bool is_in_ping = false;
#if !defined(__chess__)
        __attribute__((section(".data")))
#endif
        static bool is_o_ping = false;

        alignas(aie::vector_decl_align) bf16 prev_m_local[lq];
        alignas(aie::vector_decl_align) bf16 new_m_local[lq];
        alignas(aie::vector_decl_align) float c[lq];
        alignas(aie::vector_decl_align) float l[lq];
        alignas(aie::vector_decl_align) bf16 l_bf16[lq];

#if defined(__chess__)
        static const aie::vector<bf16, lq> neg_inf = aie::broadcast<bf16, lq>(-0x1.FEp127f);
        static const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#else
        const aie::vector<bf16, lq> neg_inf = aie::broadcast<bf16, lq>(-0x1.FEp127f);
        const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#endif

        AIE_LOCK_LOOP_CTR i = 0;
        int L_div_l;
        do{
            bf16 * q_head = q + row * lq * dh;

            for (AIE_LOCK_LOOP_CTR sp = 0; sp < nsub; sp++){
                const bool active = (active_mask >> sp) & 1;
                _lock_acquire(q_cons_lock);

                const int pointer_block_q = L_begin_buffer[0] + i * Q_CHUNK;
                const int window_size = window_size_buffer[0];
                int pointer_block_k = pointer_block_q - window_size;
                pointer_block_k = pointer_block_k > 0 ? pointer_block_k : 0;
                int pointer_block_inner_k = pointer_block_q - window_size;
                pointer_block_inner_k =
                    pointer_block_inner_k > -16 ? pointer_block_inner_k : -16;
                const int kv_blocks =
                    ((pointer_block_q + Q_CHUNK + 128 - 1) - pointer_block_k) / 128;

                if (!active) {
                    // Drain exactly 16 chunks per 128-key block (8 K, 8 V).
                    for (int block_idx = 0; block_idx < kv_blocks; block_idx++)
                        for (int j = 0; j < 2 * lq; j++){
                            _lock_acquire(code_cons_lock);
                            _lock_acquire(rms_cons_lock);
                            _lock_release(code_prod_lock);
                            _lock_release(rms_prod_lock);
                        }
                    _lock_release(q_prod_lock);
                    continue;
                }

                aie::store_v(prev_m_local, neg_inf);
                aie::store_v(new_m_local, neg_inf);
                aie::store_v(c, one);
                aie::store_v(l, aie::broadcast<float, lq>(0.0f));
                zero_vectorized<float, lq * dh>(y);

                int valid_rows = L_valid_buffer[0];
                if (valid_rows < 0) valid_rows = 0;
                if (valid_rows > lq) valid_rows = lq;
                const int pointer_block_inner_q = pointer_block_q;
                const int head_sel = head_base + sp;

                for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                    for (int j = 0; j < lq; j++){
                        aie::vector<bf16, lk> m_vec = aie::broadcast<bf16, lk>(*(prev_m_local + j));
                        aie::store_v(m + j * lk, m_vec);
                    }
                    for (int j = 0; j < 8; j++){
                        const int block_location = block_idx * 8 + j;
                        const int pointer_block_inner_k_current =
                            pointer_block_k + block_location * 16;
                        _lock_acquire(code_cons_lock);
                        _lock_acquire(rms_cons_lock);
                        is_in_ping = !is_in_ping;
                        int8_t *codes_buf = is_in_ping ? code_ping : code_pong;
                        int8_t *rms_buf = is_in_ping ? rms_ping : rms_pong;
                        const uint8_t *codes =
                            (const uint8_t *)codes_buf + head_sel * 2048;
                        const uint16_t *rms_ptr =
                            (const uint16_t *)(rms_buf + head_sel * 64);
                        const aie::vector<bf16, 16> rms =
                            tq4aie::rms16_plane4(rms_ptr);
                        tq4aie::expand_codes(codes, scratch,
                                             (const uint16_t *)lut_ab,
                                             (const uint16_t *)lut_cd);
                        if (valid_rows > 0) {
                            _attn_qk8<bf16, bf16, dh/8, lk/8, 8, 8, 8>(
                                s + j * lq * lk, q_head, scratch);
                            scale_scores_chunk_by_rms(s + j * lq * lk, rms);
                            for (int z = valid_rows; z < lq; z++)
                                zero_vectorized<bf16, lk>(s + j * lq * lk + z * lk);
                        } else {
                            for (int z = 0; z < lq; z++)
                                zero_vectorized<bf16, lk>(s + j * lq * lk + z * lk);
                        }
                        _lock_release(code_prod_lock);
                        _lock_release(rms_prod_lock);
                        apply_mask_and_get_max(s + j * lq * lk, m,
                                               pointer_block_inner_k,
                                               pointer_block_inner_q,
                                               pointer_block_inner_k_current);
                    }
                    for (int j = 0; j < lq; j++){
                        aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m + j * lk);
                        bf16 vm = aie::reduce_max(m_vec);
                        *(new_m_local + j) = (bf16)vm;
                    }
                    apply_softmax(s, new_m_local);
                    calculate_c(c, prev_m_local, new_m_local);
                    reorder_s8(s);
                    calculate_l8(l, c, s);
                    calculate_y(y, c);
                    for (int j = 0; j < 8; j++){
                        _lock_acquire(code_cons_lock);
                        _lock_acquire(rms_cons_lock);
                        is_in_ping = !is_in_ping;
                        int8_t *codes_buf = is_in_ping ? code_ping : code_pong;
                        int8_t *rms_buf = is_in_ping ? rms_ping : rms_pong;
                        const uint8_t *codes =
                            (const uint8_t *)codes_buf + head_sel * 2048;
                        const uint16_t *rms_ptr =
                            (const uint16_t *)(rms_buf + head_sel * 64);
                        const aie::vector<bf16, 16> rms =
                            tq4aie::rms16_plane4(rms_ptr);
                        tq4aie::expand_codes_v(codes, scratch,
                                               (const uint16_t *)lut_ab,
                                               (const uint16_t *)lut_cd);
                        _attn_fv8_rms<bf16, float, lk/8, dh/8, 8, 8, 8>(
                            y, s + j * lq * lk, scratch, rms);
                        _lock_release(code_prod_lock);
                        _lock_release(rms_prod_lock);
                    }
                    aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
                    aie::store_v(prev_m_local, prev_m_local_vec);
                }
                // Plane4 stores K/V in the rotated (TQ4) domain: bring one
                // head's accumulated y back before normalization by l.
                tq4aie::from_domain_rows(y, 8, dh, 0x1234u);
                _lock_release(q_prod_lock);
                aie::vector<float, lq> l_vec = aie::load_v<lq>(l);
                l_vec = aie::inv(l_vec);
                aie::accum<accfloat, lq> l_acc;
                l_acc.from_vector(l_vec);
                aie::store_v(l_bf16, l_acc.template to_vector<bf16>());
                for (int o_row = 0; o_row < lq / 8; o_row++){
                    for (int o_col = 0; o_col < dh / 8; o_col++){
                        _lock_acquire(o_prod_lock);
                        is_o_ping = !is_o_ping;
                        bf16 *o = is_o_ping ? o_ping : o_pong;
                        scale_div_aie(o, l_bf16 + o_row * 8,
                                      y + o_row * 8 * dh + o_col * 64);
                        _lock_release(o_cons_lock);
                    }
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}
