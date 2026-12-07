// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

#include <aie_api/aie.hpp>
#include "common.h"
#include <math.h>
#include "attn_kernel.h"
#if defined(TQ4_KV)
#include "tq4_aie.h"
#endif    

constexpr int q_prod_lock = 0;
constexpr int q_cons_lock = 1;
constexpr int in_prod_lock = 2;
constexpr int in_cons_lock = 3;
constexpr int o_prod_lock = 4;
constexpr int o_cons_lock = 5;

extern "C" {
    void attn(
        bf16 *__restrict o_ping,
        bf16 *__restrict o_pong,
        bf16 *__restrict q,
        bf16 *__restrict in_ping,
        bf16 *__restrict in_pong,
#if defined(TQ4_KV)
        bf16 * kq_scratch,           ///< lk x dh, dequantised block
#endif
        bf16 * s,
        bf16 * m,
        float * y,
        int * L_begin_buffer,
        int * L_chunks_buffer,
        int * window_size_buffer,
        int * L_valid_buffer,
        const int row, 
        const int col
    ){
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
        static const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        static const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#else
        // Peano: build these at runtime. A function-local `static const` with a
        // non-trivial constructor needs a guard variable in .bss, and Peano's CDO
        // loader does not zero .bss, so the guard can already be set on entry and
        // the constructor never runs, leaving both vectors undefined.
        const aie::vector<bf16, 16> neg_inf = aie::broadcast<bf16, 16>(-0x1.FEp127f);
        const aie::vector<float, lq> one = aie::broadcast<float, lq>(1.0f);
#endif

        AIE_LOCK_LOOP_CTR i = 0;
        int L_div_l;
        int pointer_block_q = 0;
        int pointer_block_inner_q = 0;
        int pointer_block_k = 0;
        int pointer_block_inner_k = 0;
        int block_location = 0;
        int pointer_block_inner_k_current = 0;
        do{
            aie::store_v(prev_m_local, neg_inf);
            aie::store_v(new_m_local, neg_inf);
            aie::store_v(c, one);
            zero_vectorized<float, lq>(l);
            zero_vectorized<float, lq * dh>(y);

            _lock_acquire(q_cons_lock);
            // apply softmax
            // determine lq
            pointer_block_q = L_begin_buffer[0] + i * 128;
            pointer_block_inner_q = pointer_block_q + col * 16 + row * 32;
            // **How many of this CT's 16 query rows are real.** The host pads
            // the window to 128 rows; on a short verify batch (L=8) only the
            // first CT has any, and it has 8 of its 16. Everything above
            // `valid_rows` is padding whose output the host drops, so its two
            // 8-row mmuls are skipped. The KV broadcast still has to be
            // consumed: the locks below are what paces the memtile, and a CT
            // that skipped them would hang the round.
            const int q_row_base = i * 128 + col * 16 + row * 32;
            int valid_rows = L_valid_buffer[0] - q_row_base;
            valid_rows = valid_rows < 0 ? 0 : (valid_rows > lq ? lq : valid_rows);
            // determine lk
            int window_size = window_size_buffer[0];
            pointer_block_k = pointer_block_q - window_size;
            pointer_block_k = pointer_block_k > 0 ? pointer_block_k : 0;
            // determine llk
            pointer_block_inner_k = pointer_block_inner_q - window_size;
            pointer_block_inner_k = pointer_block_inner_k > -16 ? pointer_block_inner_k : -16;
            int kv_blocks = ((pointer_block_q + 128 + 128 - 1) - pointer_block_k) / 128;
            for (int block_idx = 0; block_idx < kv_blocks; block_idx++){
                for (int j = 0; j < lq; j++){
                    aie::vector<bf16, lk> m_vec = aie::broadcast<bf16, lk>(*(prev_m_local + j));
                    aie::store_v(m + j * lk, m_vec);
                }
                for (int j = 0; j < 8; j++){
                    block_location = block_idx * 8 + j;
                    pointer_block_inner_k_current = pointer_block_k + block_location * 16;
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *k = is_in_ping ? in_ping : in_pong;
#if defined(TQ4_KV)
                    // The in payload is `lk` packed rows of 136 B:
                    // [0..128) 4-bit indices (rotated), [128..132) RMS f32.
                    // q arrives already rotated, so a key is a LUT lookup.
                    float rms_local[lk];
                    {
                        // Lloyd-Max 4-bit codebook, N(0,1); constant per model.
                        const float cb[16] = {
                            -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
                             0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
                        };
                        const uint8_t* rows = (const uint8_t*)k;
                        for (int kk = 0; kk < lk; kk++) {
                            const uint8_t* row = rows + (size_t)kk * 136;
                            for (int c = 0; c < dh; c++)
                                kq_scratch[kk * dh + c] =
                                    (bf16)cb[(row[c >> 1] >> (4 * (c & 1))) & 0xF];
                            float r;
                            __builtin_memcpy(&r, row + 128, sizeof(r));
                            rms_local[kk] = r;
                        }
                    }
                    k = kq_scratch;
#endif
                    if (valid_rows > 8) {
                        _attn_qk<bf16, bf16, lq/8, dh/8, lk/8, 8, 8, 8>(s + j * lq * lk, q + col * lq * dh, k);
                    } else if (valid_rows > 0) {
                        _attn_qk8<bf16, bf16, dh/8, lk/8, 8, 8, 8>(s + j * lq * lk, q + col * lq * dh, k);
                        // The second 8-row block is padding; zero its scores
                        // so the 16-lane softmax stays finite. Its y/o are
                        // written and dropped by the host.
                        for (int z = 8; z < lq; z++)
                            zero_vectorized<bf16, lk>(s + j * lq * lk + z * lk);
                    } else {
                        for (int z = 0; z < lq; z++)
                            zero_vectorized<bf16, lk>(s + j * lq * lk + z * lk);
                    }
#if defined(TQ4_KV)
                    // q.k in the rotated domain is `dot * rms_k`.
                    for (int z = 0; z < lq; z++)
                        for (int kk = 0; kk < lk; kk++)
                            s[j * lq * lk + z * lk + kk] = (bf16)(
                                (float)s[j * lq * lk + z * lk + kk] * rms_local[kk]);
#endif
                    _lock_release(in_prod_lock);
                    apply_mask_and_get_max(s + j * lq * lk, m, pointer_block_inner_k, pointer_block_inner_q, pointer_block_inner_k_current);
                }
                for (int j = 0; j < lq; j++){
                    aie::vector<bf16, lk> m_vec = aie::load_v<lk>(m + j * lk);
                    bf16 vm = aie::reduce_max(m_vec);
                    *(new_m_local + j) = (bf16)vm;
                }
                apply_softmax(s, new_m_local);
                calculate_c(c, prev_m_local, new_m_local);
                reorder_s(s);
                calculate_l(l, c, s);
                calculate_y(y, c);
                for (int j = 0; j < 8; j++){
                    _lock_acquire(in_cons_lock);
                    is_in_ping = !is_in_ping;
                    bf16 *v = is_in_ping ? in_ping : in_pong;
#if defined(TQ4_KV)
                    // V rows are the same 136-byte format as K. The AV
                    // accumulator is `y += (p * rms_v) * c_v` in the rotated
                    // domain; y is rotated back once per block, below.
                    float rms_v[lk];
                    {
                        const float cbv[16] = {
                            -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
                             0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
                        };
                        const uint8_t* rows = (const uint8_t*)v;
                        for (int kk = 0; kk < lk; kk++) {
                            const uint8_t* row = rows + (size_t)kk * 136;
                            for (int c = 0; c < dh; c++)
                                kq_scratch[kk * dh + c] =
                                    (bf16)cbv[(row[c >> 1] >> (4 * (c & 1))) & 0xF];
                            float r;
                            __builtin_memcpy(&r, row + 128, sizeof(r));
                            rms_v[kk] = r;
                        }
                    }
                    for (int z = 0; z < lq; z++)
                        for (int kk = 0; kk < lk; kk++)
                            s[j * lq * lk + z * lk + kk] = (bf16)(
                                (float)s[j * lq * lk + z * lk + kk] * rms_v[kk]);
                    v = kq_scratch;
#endif
                    if (valid_rows > 8)
                        _attn_fv<bf16, float, lq/8, lk/8, dh/8, 8, 8, 8>(y, s + j * lq * lk, v);
                    else if (valid_rows > 0)
                        _attn_fv8<bf16, float, lk/8, dh/8, 8, 8, 8>(y, s + j * lq * lk, v);
                    _lock_release(in_prod_lock);
                }
                aie::vector<bf16, lq> prev_m_local_vec = aie::load_v<lq>(new_m_local);
                aie::store_v(prev_m_local, prev_m_local_vec);
            }
#if defined(TQ4_KV)
            // Back out of the rotated domain once per block, not per key.
            for (int r = 0; r < lq; r++)
                tq4aie::from_domain(y + (size_t)r * dh, dh, 0x1234u);
#endif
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
                    scale_div_aie(o, l_bf16 + o_row * 8, y + o_row * 8 * dh + o_col * 64);
                    // passThrough_aie(y + o_row * 8 * dh + o_col * 64, o);
                    _lock_release(o_cons_lock);
                }
            }
            i++;
            L_div_l = L_chunks_buffer[0];
        } while (i < L_div_l);
    }
}