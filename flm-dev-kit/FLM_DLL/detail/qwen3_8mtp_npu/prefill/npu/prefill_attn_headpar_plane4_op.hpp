// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
// Portions of this file consist of AI-generated content.

/// \file prefill/npu/prefill_attn_headpar_plane4_op.hpp
/// \brief Head-parallel plane4 attention core for the L <= 8 verify batch.
///
/// Same contract as `prefill_attn_headpar_op_t` (one dispatch per window per
/// layer, q/o staging BOs owned here, cache BO passed in), except that the
/// cache is the layer's 4-bit plane4 BO (`cache4_`) and Q is rotated into the
/// TQ4 codebook domain into this op's internal q buffer. The caller's fp32 Q
/// rows are never mutated, so the bf16 headpar / lq8 / lq16 fallbacks keep
/// their plain-domain input.
#ifndef __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_PLANE4_OP_HPP__
#define __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_PLANE4_OP_HPP__

#include "prefill/npu/prefill_attn_headpar_plane4_sequence.hpp"
#include "verify/npu/tq4_plane4.hpp"
#include "speculate/npu/proj_op.hpp"   // PROF8_DEV, host_par_min
#include "common/cpu_simd.hpp"

#include "npu_utils/npu_utils.hpp"
#include "buffer.hpp"
#include "typedef.hpp"

#include <cstring>
#include <stdexcept>
#include <string>

namespace q38npu {

namespace seq_hpp4 = headpar_plane4_attn;

template <class Layout>
class prefill_attn_headpar_plane4_op_t {
public:
    static constexpr int CHUNK = seq_hpp4::Q_CHUNK;   // 64, the padded window

    prefill_attn_headpar_plane4_op_t(
        npu_app a, const Layout& layout,
        const seq_hpp4::rtp_addresses& r = seq_hpp4::rtp_addresses{})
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
    const seq_hpp4::rtp_addresses& rtp() const { return rtp_; }

    void set_layout(const Layout& layout) {
        if (layout.plane_rows() == t_.plane_rows() && layout.DQ == t_.DQ) return;
        t_ = layout;
        DQ_ = (size_t)t_.DQ;
        have_seq_ = false;
    }

    /// \param q_rows  [L][DQ] fp32, post-q_norm post-RoPE (plain domain)
    /// \param L       real query rows, 1..8
    /// \param L_begin absolute position of q_rows[0]
    /// \param cache   the layer's 4-bit plane4 BO (`cache4_`)
    /// \param o_rows  [L][DQ] fp32 out, ungated
    void run(const float* q_rows, int L, int L_begin,
             buffer<bf16>& cache, float* o_rows) {
        if (L <= 0) return;
        if (L > 8)
            throw std::runtime_error(
                "prefill_attn_headpar_plane4_op::run: L " + std::to_string(L) +
                " > 8 -- this core serves the verify batch only");
        if (!t_.plane4)
            throw std::runtime_error(
                "prefill_attn_headpar_plane4_op::run: the layout has no plane4");
        if (cache.size() != t_.plane4_words())
            throw std::runtime_error(
                "prefill_attn_headpar_plane4_op::run: the cache BO is " +
                std::to_string(cache.size()) + " bf16, the plane4 wants " +
                std::to_string(t_.plane4_words()) +
                " -- set_layout() was not applied after a grow");
        if (L_begin < 0 || (size_t)L_begin + CHUNK > t_.plane_rows())
            throw std::runtime_error(
                "prefill_attn_headpar_plane4_op::run: [" +
                std::to_string(L_begin) + ", " + std::to_string(L_begin + L) +
                ") needs keys through " +
                std::to_string(L_begin + CHUNK) + ", past the cache's " +
                std::to_string(t_.plane_rows()) + " rows");

        // q in, rotated head by head into the TQ4 codebook domain. The
        // caller's q_rows stay untouched for any bf16 fallback.
        bf16* qd = q_.data();
        const size_t n = (size_t)L * DQ_;
        const int heads = (int)(DQ_ / 256);
#pragma omp parallel for schedule(static) if (n >= q38npu::host_par_min())
        for (int r = 0; r < L; r++)
            for (int h = 0; h < heads; h++) {
                float vv[256];
                for (int c = 0; c < 256; c++)
                    vv[c] = q_rows[(size_t)r * DQ_ + (size_t)h * 256 + c];
                qwen38::tq4::to_domain(vv, 256, 0x1234u);
                q38simd::f32_to_bf16(qd + (size_t)r * DQ_ + (size_t)h * 256,
                                     vv, 256);
            }
        // Rows above L repeat the last real one; the caller drops them, and a
        // duplicated row cannot produce a NaN.
        for (int r = L; r < CHUNK; r++)
            std::memcpy(qd + (size_t)r * DQ_, qd + (size_t)(L - 1) * DQ_,
                        DQ_ * sizeof(bf16));
        q_.sync_to_device();

        if (!have_seq_ || L_begin != seq_begin_ || L != seq_valid_) {
            seq_hpp4::gen_headpar_plane4_attn_seq<Layout>(
                app_.seq(), t_, L_begin, L, rtp_);
            seq_begin_ = L_begin;
            seq_valid_ = L;
            have_seq_  = true;
        }

        const ert_cmd_state st = PROF8_DEV(app_(o_, q_, cache));
        if (st != ERT_CMD_STATE_COMPLETED)
            throw std::runtime_error(
                "prefill_attn_headpar_plane4_op::run: dispatch state " +
                std::to_string((int)st) + " at L_begin " +
                std::to_string(L_begin) + " -- a timeout is a sequence bug or a "
                "stale RTP address (diff rtp_addresses.txt against "
                "headpar_plane4_attn::rtp_addresses)");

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
    seq_hpp4::rtp_addresses     rtp_;
    buffer<bf16>                q_;
    buffer<bf16>                o_;
    size_t                      DQ_        = 0;
    int                         seq_begin_ = -1;
    int                         seq_valid_ = -1;
    bool                        have_seq_  = false;
};

using prefill_attn_op_headpar_plane4 =
    prefill_attn_headpar_plane4_op_t<attn_layout>;

} // namespace q38npu

#endif  // __QWEN3_8MTP_NPU_PREFILL_ATTN_HEADPAR_PLANE4_OP_HPP__
