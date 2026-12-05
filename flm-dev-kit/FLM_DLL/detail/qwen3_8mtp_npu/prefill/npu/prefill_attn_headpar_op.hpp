// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file prefill/npu/prefill_attn_headpar_op.hpp
/// \brief The head-parallel prefill core on the NPU.
///
/// Same contract as `prefill_attn_op_t`: one dispatch per window per layer over
/// a KV cache someone else owns, `o = softmax(q K^T / sqrt(d) + causal) V`.
/// What changes is the decomposition. Each of the 24 computing CTs runs the
/// lq=8 block loop for exactly one q head over the whole context, so the output
/// is the single-walk arithmetic bit for bit; there is no partial state and no
/// host combine. Six compute columns walk four KV heads in eight sub-passes;
/// the q hubs at columns 3 and 7 relay four-head blocks.
#ifndef __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_OP_HPP__
#define __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_OP_HPP__

#include "prefill/npu/prefill_attn_headpar_sequence.hpp"
#include "speculate/npu/proj_op.hpp"   // PROF8_DEV
#include "common/cpu_simd.hpp"

#include "npu_utils/npu_utils.hpp"
#include "buffer.hpp"
#include "typedef.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace q38npu {

namespace seq_hp = headpar_attn;

template <class Layout>
class prefill_attn_headpar_op_t {
public:
    static constexpr int CHUNK = seq_hp::Q_CHUNK;   // 64, the padded window

    prefill_attn_headpar_op_t(npu_app a, const Layout& layout,
                              const seq_hp::rtp_addresses& r = seq_hp::rtp_addresses{})
        : app_(std::move(a)), t_(layout), rtp_(r) {
        DQ_ = (size_t)t_.DQ;
        q_ = app_.create_bo_buffer<bf16>((size_t)CHUNK * DQ_);
        o_ = app_.create_bo_buffer<bf16>((size_t)CHUNK * DQ_);
        q_.memset((bf16)0);
        o_.memset((bf16)0);
        q_.sync_to_device();
        o_.sync_to_device();
    }

    const Layout& layout() const { return t_; }
    const seq_hp::rtp_addresses& rtp() const { return rtp_; }

    void set_layout(const Layout& layout) {
        if (layout.plane_rows() == t_.plane_rows() && layout.DQ == t_.DQ) return;
        t_ = layout;
        DQ_ = (size_t)t_.DQ;
        have_seq_ = false;
    }

    /// \param q_rows  [L][DQ] fp32, post-q_norm post-RoPE
    /// \param L       real query rows, 1..8
    /// \param L_begin absolute position of q_rows[0]; the cache must hold
    ///                rows [0, L_begin + L)
    /// \param cache   the layer's cache BO, `attn_layout`'s two planes
    /// \param o_rows  [L][DQ] fp32 out, ungated
    void run(const float* q_rows, int L, int L_begin,
             buffer<bf16>& cache, float* o_rows) {
        if (L <= 0) return;
        if (L > 8)
            throw std::runtime_error(
                "prefill_attn_headpar_op::run: L " + std::to_string(L) +
                " > 8 -- this core serves the verify batch only");
        if (cache.size() != t_.kv_cache_size)
            throw std::runtime_error(
                "prefill_attn_headpar_op::run: the cache BO is " +
                std::to_string(cache.size()) + " bf16, the layout wants " +
                std::to_string(t_.kv_cache_size) +
                " -- set_layout() was not applied after a grow");

        // The kernel walks keys through ceil((L_begin + CHUNK) / 128) * 128
        // rows; the cache has no apron to absorb the padding.
        const int kv_end =
            (L_begin + CHUNK + seq_hp::KV_CHUNK - 1) / seq_hp::KV_CHUNK
            * seq_hp::KV_CHUNK;
        if (L_begin < 0 || (size_t)kv_end > t_.plane_rows())
            throw std::runtime_error(
                "prefill_attn_headpar_op::run: [" + std::to_string(L_begin) +
                ", " + std::to_string(L_begin + L) + ") needs keys through " +
                std::to_string(kv_end) + ", past the cache's " +
                std::to_string(t_.plane_rows()) + " rows");

        // q in, rows above L repeat the last real one: they are dropped by the
        // caller, but a duplicated row cannot produce a NaN.
        bf16* qd = q_.data();
        const size_t n = (size_t)L * DQ_;
#pragma omp parallel for schedule(static) if (n >= q38npu::host_par_min())
        for (int r = 0; r < L; r++)
            q38simd::f32_to_bf16(qd + (size_t)r * DQ_,
                                 q_rows + (size_t)r * DQ_, DQ_);
        for (int r = L; r < CHUNK; r++)
            std::memcpy(qd + (size_t)r * DQ_, qd + (size_t)(L - 1) * DQ_,
                        DQ_ * sizeof(bf16));
        q_.sync_to_device();

        if (!have_seq_ || L_begin != seq_begin_ || L != seq_valid_) {
            seq_hp::gen_headpar_attn_seq<Layout>(app_.seq(), t_, L_begin, L, rtp_);
            seq_begin_ = L_begin;
            seq_valid_ = L;
            have_seq_  = true;
        }

        const ert_cmd_state st = PROF8_DEV(app_(o_, q_, cache));
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error(
                "prefill_attn_headpar_op::run: dispatch state " +
                std::to_string((int)st) + " at L_begin " +
                std::to_string(L_begin) + " -- a timeout is a sequence bug or a "
                "stale RTP address (diff attn.mlir.prj/input_with_addresses.mlir "
                "against headpar_attn::rtp_addresses)");

        o_.sync_from_device();
        const bf16* od = o_.data();
        const size_t m = (size_t)L * DQ_;
#pragma omp parallel for schedule(static) if (m >= q38npu::host_par_min())
        for (int r = 0; r < L; r++)
            q38simd::bf16_to_f32(o_rows + (size_t)r * DQ_,
                                 od + (size_t)r * DQ_, DQ_);
    }

private:
    npu_app                     app_;
    Layout                      t_;
    seq_hp::rtp_addresses       rtp_;
    buffer<bf16>                q_;
    buffer<bf16>                o_;
    size_t                      DQ_        = 0;
    int                         seq_begin_ = -1;
    int                         seq_valid_ = -1;
    bool                        have_seq_  = false;
};

using prefill_attn_op_headpar = prefill_attn_headpar_op_t<attn_layout>;

} // namespace q38npu

#endif  // __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_OP_HPP__
