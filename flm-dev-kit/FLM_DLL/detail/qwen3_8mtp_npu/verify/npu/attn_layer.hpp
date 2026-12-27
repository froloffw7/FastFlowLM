// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file verify/npu/attn_layer.hpp
/// \brief One gated full-attention block on the NPU: a third implementation
///        of qwen38::decoder_layer, and the one the engine picks whenever it
///        has a device. The CPU attention layer stays as the reference the
///        drivers score against.
///
/// Each layer owns its weight, norm, rope and KV cache BOs; attn_engine holds
/// what all 16 share (the app, its sequence, the layout, the x BO).
///
/// The bitstream is compiled at L_TOKENS = 8 and dispatches nothing else, so
/// forward() tiles any L into 8-row passes and pads the last.
#ifndef __QWEN3_8MTP_NPU_ATTN_LAYER_HPP__
#define __QWEN3_8MTP_NPU_ATTN_LAYER_HPP__

#include "common/layer.hpp"
#include "common/cpu_ref_common.hpp"   // cpu_ref::release_qmat_pages
#include "common/cpu_ref_attention_layer.hpp"   // FLM_PLANE4_DUMP_ROWS reference
#include "common/cpu_simd.hpp"   // the vectorised fp32 -> bf16 marshalling
#include "common/npu/decode_prof.hpp"   // DPROF_*, no-ops without DECODE_PROFILE=1
#include "verify/npu/attn_sequence.hpp"
#include "verify/npu/tq_sim.hpp"
#include "verify/npu/tq4_plane.hpp"
#include "verify/npu/tq4_plane4.hpp"

#include "npu_utils/npu_utils.hpp"
#include "buffer.hpp"
#include "typedef.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <array>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace q38npu {

/// TQ4 codebook and rotation seed, shared with kernel/tq4_aie.h and the host
/// packing helper (verify/npu/tq4_plane.hpp). One seed for every head/layer:
/// the kernel's inverse transform uses the same constant.
inline constexpr const float (&tq4_cb)[16] = ::flm::tq4::CB;
/// M0: the 5-bit V codebook is gone -- V now uses `tq4_cb` like K.  Kept as a
/// note for the 5-bit fallback: it was the 32-level Lloyd-Max table for N(0,1).

inline constexpr uint32_t tq4_seed = ::flm::tq4::SEED;

// ==========================================================================
/// What the 16 attention layers share: the app, its sequence, and the x BO.
/// Members are public -- this is a shared context, not an abstraction.
struct attn_engine {
    npu_app            app;
    attn_layout        t;
    attn_rtp_addresses rtp;
    buffer<bf16>       x;      ///< arg 0: x in, o / down scratch, h2 out
    int                ctx = 0;
    /// True when the plane4 head-parallel core is staged: the 4-bit plane is
    /// the direct target for L <= 8 appends and decode/verify never expands the
    /// bf16 staging. Set by layer_stack once the optional core is registered.
    bool               direct_plane4 = false;

    attn_engine(npu_app a, const attn_layout& layout,
                const attn_rtp_addresses& r = attn_rtp_addresses{})
        : app(std::move(a)), t(layout), rtp(r) {
        x = app.create_bo_buffer<bf16>(t.x_words +
                                       (t.rope_dump ? attn_layout::ROPE_DUMP_WORDS : 0));
        x.memset((bf16)0);          // the o / down regions are never written
        x.sync_to_device();
        gen_attn_layer_seq(app.seq(), t, ctx, rtp);
    }

    /// Keys already in the cache when the next pass starts. Baked into the
    /// sequence, so changing it regenerates ~1000 descriptors -- once per pass,
    /// not once per layer, since all 16 enter a pass at the same length.
    void set_ctx(int n) {
        if (n == ctx) return;
        // The pass writes L_TOKENS rows from here and replays through them,
        // whatever L the caller asked for -- so the WHOLE of it has to fit, not
        // just its first row. The cache has no apron to absorb the overhang.
        if (n < 0 || n + t.L_TOKENS > t.MAX_L)
            throw std::runtime_error("attn_engine::set_ctx(" + std::to_string(n) +
                                     "): a pass from here writes through " +
                                     std::to_string(n + t.L_TOKENS) +
                                     ", outside a cache of MAX_L " +
                                     std::to_string(t.MAX_L));
        ctx = n;
        gen_attn_layer_seq(app.seq(), t, ctx, rtp);
    }

    /// Grow the layout. Never shrinks. Each layer then regrows its own cache BO.
    void grow(int max_len) {
        // The cache's alignment, not the replay's: PREFILL_CHUNK is what
        // attn_layout::build() requires, and it covers L_CHUNK. A request from
        // anywhere therefore lands on a legal buffer size.
        const int chunk = attn_cache::PREFILL_CHUNK;
        max_len = (max_len + chunk - 1) / chunk * chunk;
        if (max_len <= t.MAX_L) return;
        t = attn_layout::build(max_len, t.L_TOKENS);
        // The verify sequence is legal while the pass fits the cache. A single
        // descriptor walks at most replay_context() rows, so _replay_kv_cache
        // splits anything longer; above replay_capacity() there is no legal
        // sequence at all. set_ctx() will regenerate it if the verify path is
        // ever entered again from a legal cursor.
        if (ctx + t.L_TOKENS <= attn_cache::replay_capacity())
            gen_attn_layer_seq(app.seq(), t, ctx, rtp);
    }
};

// ==========================================================================
/// One gated full-attention layer, executed on the NPU.
///
/// **`packed_` selects the truth.** Two BOs hold this layer's K/V rows and
/// exactly one of them is current:
///
///   - `packed_ == false`: `cache_` (the bf16 staging) is the truth and the
///     4-bit plane `cache4_` is stale -- to_packed() re-creates it before a
///     dispatch that reads codes;
///   - `packed_ == true`: `cache4_` is the truth and the staging is stale --
///     to_bf16() re-creates it from the plane when a bf16 consumer needs it.
///
/// The staging plane is **always bf16**: it is what the prefill core reads and
/// what the snapshot ABI (read_rows/write_rows) carries, for both cache
/// formats. For plane4 the staging BO is **released** whenever `cache4_` is
/// the truth (right after to_packed() / a packed write_rows()), and is
/// re-created on demand by _ensure_staging() whenever a bf16 consumer needs
/// it -- that is what keeps the steady-state KV footprint at the format's
/// 1056 B/key instead of 5152. The slot format (V4/non-plane4) keeps `cache_`
/// as its one cache and nothing here releases it. Every function below that
/// touches a cache BO updates `packed_` and names the BO it touched, and
/// to_packed()/to_bf16() are the only converters between the two: a third
/// path is how the two copies silently disagree.
class npu_attn_layer final : public qwen38::decoder_layer,
                             private qwen38::layer_state_slots {
public:
    /// Allocates this layer's four BOs and fills the three weight ones. 205 MB
    /// and one reorder pass, paid at load; nothing moves per dispatch.
    ///
    /// All four must come from the engine's own app -- a BO from a second app
    /// does not fault, the dispatch simply never completes.
    npu_attn_layer(attn_engine* eng, const cpu_ref::safetensors& q4nx, int layer)
        : eng_(eng), layer_(layer) {
        const attn_layout& t = eng_->t;
        plane_rows_ = t.plane_rows();

        proj_  = eng_->app.create_bo_buffer<u8>(t.proj_bytes);
        rms_   = eng_->app.create_bo_buffer<bf16>(t.rms_words);
        rope_  = eng_->app.create_bo_buffer<bf16>(t.rope_words);
        rope_.memset((bf16)0);
        if (t.plane4) {
            // The verify core's window (1056 B/key). The bf16 staging (4096
            // B/key) is allocated on demand by _ensure_staging() when a bf16
            // consumer (prefill, to_bf16, a snapshot/append) needs it, and
            // released again once to_packed() makes the plane the truth, so a
            // loaded/decode-idle engine holds only the 4-bit plane.
            cache4_ = eng_->app.create_bo_buffer<bf16>(t.plane4_words());
            cache4_.memset((bf16)0);
            cache4_.sync_to_device();
            packed_ = true;   // the zeroed plane is the truth until staging is made
        } else {
            // The bf16 plane: the prefill core reads it and it is the one cache
            // (slot format / V4 path -- never released).
            cache_ = eng_->app.create_bo_buffer<bf16>(t.kv_cache_size);
            cache_.memset((bf16)0);
        }

        // bf16 is a class with a private raw_bits_; the staging functions emit
        // raw bit patterns, so these are copies of the representation.
        stage_attn_proj_weights(proj_.data(), q4nx, t, layer);
        stage_attn_rms_weights(reinterpret_cast<uint16_t*>(rms_.data()),
                               q4nx, t, layer);
        stage_attn_qk_norm(reinterpret_cast<uint16_t*>(rope_.data()) + t.rope_w_offset,
                           q4nx, t, layer);

        proj_.sync_to_device();
        rms_.sync_to_device();
        rope_.sync_to_device();
        if (!t.plane4) cache_.sync_to_device();

        // The q4_k projections now live in proj_ on the device; drop their
        // clean model.q4nx mmap pages. rms_ and rope_ held only small bf16 norm
        // gains, not quantised tensors.
        const std::string p = "model.layers." + std::to_string(layer_) + ".";
        for (const std::string& n : {
                 p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                 p + "self_attn.v_proj.weight", p + "self_attn.o_proj.weight",
                 p + "mlp.up_proj.weight", p + "mlp.gate_proj.weight",
                 p + "mlp.down_proj.weight"})
            cpu_ref::release_qmat_pages(q4nx, n);
    }

    // ---- decoder_layer -----------------------------------------------------
    /// Any L, through the one 8-wide bitstream: tile, and pad the last tile by
    /// repeating its final row.
    ///
    /// Padding is sound because the block mask is causal -- a row at index >= n
    /// reaches only outputs at index >= n, which this drops -- and because the
    /// cursor advances by the true L, so the padding's k/v lands above it. The
    /// replay streams those rows like any other, and the kernels' mask is what
    /// keeps them out: token t reads ctx + t + 1 keys, so the last real token
    /// stops at its own row.
    void forward(const float* x, int L, const float* cos, const float* sin,
                 float* y) override {
        const attn_layout& t = eng_->t;
        if (L <= 0) return;
        if (!cos || !sin)
            throw std::runtime_error("npu_attn_layer: attention needs a rotary table");
        // Plane4: when `packed_` the plane is the truth and the bf16 staging
        // may legitimately be absent (released after to_packed()); otherwise
        // the staging must carry the current layout. The slot/V4 path keeps the
        // strict check unchanged.
        if (t.plane4 && packed_) {
            if (cache_.size() != 0 && cache_.size() != t.kv_cache_size)
                throw std::runtime_error("npu_attn_layer(" + std::to_string(layer_) +
                                         "): set_max_length() was not applied here");
        } else if (cache_.size() != t.kv_cache_size) {
            throw std::runtime_error("npu_attn_layer(" + std::to_string(layer_) +
                                     "): set_max_length() was not applied here");
        }
        // Plane4: a host prefill append leaves bf16 rows in the staging BO (the
        // prefill core reads bf16), and the verify core reads codes. The pack
        // is idempotent and O(1) once packed_, so this is the one place the
        // transition has to happen -- and it happens before the first dispatch
        // of a decode run, never inside it.
        if (t.plane4) {
            if (cache4_.size() != t.plane4_words())
                throw std::runtime_error("npu_attn_layer(" + std::to_string(layer_) +
                                         "): the 4-bit plane BO was not resized");
            to_packed();
        }
        // Against the PADDED length, not L. The loop below tiles by L_TOKENS
        // and the last tile appends a full L_TOKENS rows however few are real,
        // so a call ending at MAX_L - 1 still writes through
        // round_up(L, L_TOKENS) rows -- and there is no apron under them.
        const int L_pad = (L + t.L_TOKENS - 1) / t.L_TOKENS * t.L_TOKENS;
        if (seen_ + L_pad > t.MAX_L)
            throw std::runtime_error(
                "npu_attn_layer: KV cache overflow -- " + std::to_string(L) +
                " rows from " + std::to_string(seen_) + " append through " +
                std::to_string(seen_ + L_pad) + " (the last tile is padded to "
                "L_TOKENS), past MAX_L " + std::to_string(t.MAX_L));

        const size_t D = (size_t)t.D, R = (size_t)t.ROPE_DIM_, half = R / 2;

        for (int base = 0; base < L; base += t.L_TOKENS) {
            const int n = std::min(t.L_TOKENS, L - base);
            const float* xi = x   + (size_t)base * D;
            const float* ci = cos + (size_t)base * R;
            const float* si = sin + (size_t)base * R;

            DPROF_V(attn_ctx_us, eng_->set_ctx(seen_));
            DPROF_COUNT(attn_passes);
            DPROF_B(stage);

            // Rotary table, head of this layer's rope BO -- the one thing
            // besides x the host still writes per pass, so the one BO besides x
            // still flushed per pass. q_norm / k_norm share the BO but sit past
            // rope_w_offset and were written at load.
            //
            // Both halves of an HF row carry the same angle, so take cos once
            // and put sin behind it. Padding rows repeat row n-1.
            bf16* rp = rope_.data();
            for (int r = 0; r < t.L_TOKENS; r++) {
                const int src = std::min(r, n - 1);
                for (size_t j = 0; j < half; j++) {
                    rp[r * R + j]        = (bf16)ci[src * R + j];
                    rp[r * R + half + j] = (bf16)si[src * R + j];
                }
            }
            rope_.sync_to_device();

            // fp32 -> bf16, the lossy half of the boundary. Padding rows repeat
            // the last real row rather than zeroing: a zero row goes through
            // RMSNorm as 0 * rsqrt(eps), a real row cannot produce a NaN.
            bf16* xd = eng_->x.data();
            q38simd::f32_to_bf16(xd, xi, (size_t)n * D);
            for (int r = n; r < t.L_TOKENS; r++)
                std::memcpy(xd + r * D, xd + (n - 1) * D, D * sizeof(bf16));
            eng_->x.sync_to_device();
            DPROF_E(stage, attn_stage_us);

            // The two formats are two BOs, not two addresses: the verify
            // core's arg 4 is whichever the flag selected at build time.
            buffer<bf16>& kv = t.plane4 ? cache4_ : cache_;
            const ert_cmd_state st = DPROF_T(attn_dispatch_us,
                eng_->app(eng_->x, proj_, rms_, rope_, kv));
            if (st != ERT_CMD_STATE_COMPLETED)
                throw std::runtime_error(
                    "npu_attn_layer(" + std::to_string(layer_) +
                    "): dispatch state " + std::to_string((int)st) +
                    " -- a timeout is a sequence bug or a stale RTP address");

            DPROF_V(attn_read_us, eng_->x.sync_from_device());
            if (const char* pd = std::getenv("FLM_PLANE4_DUMP_ROWS")) {
                if (debug_plane_calls_ < 2 && n > 0 && t.plane4) {
                    debug_plane_calls_++;
                    cache4_.sync_from_device();
                    const std::string base = std::string(pd) + ".plane" +
                                             std::to_string(seen_);
                    if (FILE* fp = std::fopen(base.c_str(), "wb")) {
                        const uint8_t* bo =
                            reinterpret_cast<const uint8_t*>(cache4_.data());
                        for (int plane = 0; plane < 2; plane++)
                            for (int g = 0; g < 3; g++)
                                std::fwrite(bo + (plane ? t.p4.v_plane : t.p4.k_plane) +
                                                (size_t)g * qwen38::tq4::PLANE4_GROUP_BYTES,
                                            1, qwen38::tq4::PLANE4_GROUP_BYTES, fp);
                        std::fclose(fp);
                    }
                    if (FILE* fp = std::fopen((base + ".meta").c_str(), "w")) {
                        std::fprintf(fp, "ctx %d n %d max_l %d\n", seen_, n, t.MAX_L);
                        std::fclose(fp);
                    }
                }
            }
            if (debug_half_ && n > 0) {
                // The CPU reference is *not* reset: it walks the same context
                // the device appends to, so every pass's new rows are compared
                // in place. Its positions come from the cos/sin we hand it.
                // On the first call its cache is still empty while the device
                // already holds the host-packed prefill; seed those rows from
                // the device so the softmax sees the same keys.
                std::vector<float> ybuf((size_t)n * (size_t)t.D, 0.0f);
                if (t.plane4) {
                    // Exact seeded comparison: project q/k/v with the CPU
                    // weights, but replace every cached row (including this
                    // pass's) with the device plane's dequantized bytes.  What
                    // is left is the attention math and the read layout; if Y
                    // still differs, the device read a different row than the
                    // one the plane holds.
                    cache4_.sync_from_device();
                    const uint8_t* pb =
                        reinterpret_cast<const uint8_t*>(cache4_.data());
                    const int total = seen_ + n;
                    std::vector<float> ks((size_t)total * t.DK, 0.0f);
                    std::vector<float> vs((size_t)total * t.DK, 0.0f);
                    for (int r = 0; r < total; r++)
                        for (int h = 0; h < qwen38::tq4::PLANE4_HEADS; h++) {
                            qwen38::tq4::unpack_row4(
                                pb + t.p4.k_code_at(r, h),
                                qwen38::tq4::load_rms16(pb + t.p4.k_rms_at(r, h)),
                                tq4_cb, ks.data() + (size_t)r * t.DK + h * 256);
                            qwen38::tq4::unpack_row4(
                                pb + t.p4.v_code_at(r, h),
                                qwen38::tq4::load_rms16(pb + t.p4.v_rms_at(r, h)),
                                tq4_cb, vs.data() + (size_t)r * t.DK + h * 256);
                        }
                    debug_half_->seed_cache(ks, vs, total);
                    std::vector<float> qg((size_t)n * t.D, 0.0f);
                    std::vector<float> kk((size_t)n * t.DK, 0.0f);
                    std::vector<float> vv((size_t)n * t.DK, 0.0f);
                    std::vector<float> qh((size_t)n * t.D, 0.0f);
                    debug_half_->project_qkv_rope(xi, n, ci, si, qg, kk, vv, qh);
                    std::vector<float> attn((size_t)n * t.D, 0.0f);
                    debug_half_->attn_core(qh.data(), n, seen_, attn);
                    debug_half_->gate_out_mlp(qg.data(), attn.data(), xi, n,
                                              ybuf.data());
                    debug_ref_seen_ = seen_;
                } else {
                    debug_half_->forward(xi, n, ci, si, ybuf.data());
                }
                if (t.plane4 && !debug_prefill_done_ && seen_ > 0 &&
                    std::getenv("FLM_PLANE4_PREFILL_CHECK")) {
                    debug_prefill_done_ = true;
                    // Prefill rows: dequantized plane vs the bf16 staging they
                    // were packed from. This is the one path the appended-row
                    // checks never look at.
                    cache_.sync_from_device();
                    const bf16* stg = cache_.data();
                    const uint8_t* pb =
                        reinterpret_cast<const uint8_t*>(cache4_.data());
                    double ck = 0, cv = 0, nk = 0, mk = 0, nv = 0, mv = 0;
                    int nh = 0;
                    for (int r = 0; r < seen_; r++)
                        for (int h = 0; h < qwen38::tq4::PLANE4_HEADS; h++) {
                            float ref[256], got[256];
                            for (int c = 0; c < 256; c++)
                                ref[c] = (float)stg[t.k_at(r) + h * 256 + c];
                            qwen38::tq4::unpack_row4(
                                pb + t.p4.k_code_at(r, h),
                                qwen38::tq4::load_rms16(pb + t.p4.k_rms_at(r, h)),
                                tq4_cb, got);
                            double d = 0, na = 0, nb = 0;
                            for (int c = 0; c < 256; c++) {
                                d += (double)ref[c] * got[c];
                                na += (double)ref[c] * ref[c];
                                nb += (double)got[c] * got[c];
                            }
                            const double cc = d / std::sqrt(na * nb + 1e-30);
                            ck += cc; if (cc < mk) mk = cc;
                            nk += std::sqrt(nb / na + 1e-30);
                            for (int c = 0; c < 256; c++)
                                ref[c] = (float)stg[t.v_at(r) + h * 256 + c];
                            qwen38::tq4::unpack_row4(
                                pb + t.p4.v_code_at(r, h),
                                qwen38::tq4::load_rms16(pb + t.p4.v_rms_at(r, h)),
                                tq4_cb, got);
                            d = na = nb = 0;
                            for (int c = 0; c < 256; c++) {
                                d += (double)ref[c] * got[c];
                                na += (double)ref[c] * ref[c];
                                nb += (double)got[c] * got[c];
                            }
                            const double vc = d / std::sqrt(na * nb + 1e-30);
                            cv += vc; if (vc < mv) mv = vc;
                            nv += std::sqrt(nb / na + 1e-30);
                            nh++;
                        }
                    std::cout << "[plane4-prefill] layer " << layer_ << " rows "
                              << seen_ << ": K cos " << ck / nh << " min " << mk
                              << " norm " << nk / nh << ", V cos " << cv / nh
                              << " min " << mv << " norm " << nv / nh << "\n";
                }
                if (const char* xd = std::getenv("FLM_PLANE4_DUMP_X")) {
                    const std::string fn = std::string(xd) + ".L" +
                        std::to_string(layer_) + ".ctx" + std::to_string(seen_);
                    if (FILE* fp = std::fopen(fn.c_str(), "wb")) {
                        std::fwrite(xi, sizeof(float), (size_t)n * t.D, fp);
                        std::fclose(fp);
                    }
                }
                const auto& ck = debug_half_->cache_k();
                const auto& cv = debug_half_->cache_v();
                if (t.plane4) cache4_.sync_from_device();
                else          cache_.sync_from_device();
                const uint8_t* bo = t.plane4
                    ? reinterpret_cast<const uint8_t*>(cache4_.data())
                    : reinterpret_cast<const uint8_t*>(cache_.data());
                auto cos256 = [](const float* a, const float* b) {
                    double d = 0, na = 0, nb = 0;
                    for (int c = 0; c < 256; c++) {
                        d += (double)a[c] * b[c];
                        na += (double)a[c] * a[c];
                        nb += (double)b[c] * b[c];
                    }
                    return d / std::sqrt(na * nb + 1e-30);
                };
                const int refbase = t.plane4 ? seen_ : debug_ref_seen_;
                double sk = 0.0, sv = 0.0, npk = 0.0, nrk = 0.0, npv = 0.0, nrv = 0.0;
                int cnt = 0;
                for (int r = 0; r < n; r++) {
                    const float* kr = ck.data() + (size_t)(refbase + r) * (size_t)t.DK;
                    const float* vr = cv.data() + (size_t)(refbase + r) * (size_t)t.DK;
                    const int tr = seen_ + r;
                    for (int h = 0; h < qwen38::tq4::PLANE4_HEADS; h++) {
                        float ref[256], got[256];
                        if (t.plane4) {
                            qwen38::tq4::unpack_row4(
                                bo + t.p4.k_code_at(tr, h),
                                qwen38::tq4::load_rms16(bo + t.p4.k_rms_at(tr, h)),
                                tq4_cb, got);
                        } else {
                            const bf16* kb = reinterpret_cast<const bf16*>(bo) +
                                             t.k_at(tr) + h * 256;
                            for (int c = 0; c < 256; c++) got[c] = (float)kb[c];
                        }
                        for (int c = 0; c < 256; c++) ref[c] = kr[h * 256 + c];
                        for (int c = 0; c < 256; c++) { npk += (double)got[c] * got[c];
                                                        nrk += (double)ref[c] * ref[c]; }
                        sk = sk + cos256(ref, got);
                        if (t.plane4) {
                            qwen38::tq4::unpack_row4(
                                bo + t.p4.v_code_at(tr, h),
                                qwen38::tq4::load_rms16(bo + t.p4.v_rms_at(tr, h)),
                                tq4_cb, got);
                        } else {
                            const bf16* vb = reinterpret_cast<const bf16*>(bo) +
                                             t.v_at(tr) + h * 256;
                            for (int c = 0; c < 256; c++) got[c] = (float)vb[c];
                        }
                        for (int c = 0; c < 256; c++) ref[c] = vr[h * 256 + c];
                        for (int c = 0; c < 256; c++) { npv += (double)got[c] * got[c];
                                                        nrv += (double)ref[c] * ref[c]; }
                        sv = sv + cos256(ref, got);
                        cnt++;
                    }
                }
                (void)refbase;
                // Attention output, not just k/v: the CPU reference's
                // forward() runs the same q/k/v and softmax, so a q-order or
                // score-path defect shows up here even when the cache is right.
                const bf16* od = eng_->x.data() + t.h2_offset;
                double sy = 0.0, ny = 0.0, nyy = 0.0;
                for (int r = 0; r < n; r++)
                    for (int c = 0; c < t.D; c++) {
                        const double a = (double)od[(size_t)r * t.D + c];
                        const double b = (double)ybuf[(size_t)r * t.D + c];
                        sy += a * b; ny += a * a; nyy += b * b;
                    }
                const double ycos = sy / std::sqrt(ny * nyy + 1e-30);
                debug_ref_seen_ += n;
                std::cout << "[plane4-dump] layer " << layer_ << " ctx " << seen_
                          << " n " << n << ": K cos " << (sk / cnt)
                          << " norm " << std::sqrt(npk / nrk)
                          << ", V cos " << (sv / cnt)
                          << " norm " << std::sqrt(npv / nrv)
                          << ", Y cos " << ycos << "\n";
            }
            if (t.rope_dump) {
                std::fprintf(stderr, "[rope-dump] layer %d dir %s\n", layer_,
                             std::getenv("FLM_PLANE4_DUMP_DIR")
                                 ? std::getenv("FLM_PLANE4_DUMP_DIR") : "(null)");
                // FLM_PLANE4_DUMP: rope pass buffer + the two groups around the
                // pass, straight from the BOs. Named by layer so the host can
                // pick one; every pass/layer overwrites its own files.
                if (const char* dir = std::getenv("FLM_PLANE4_DUMP_DIR")) {
                    const std::string base = std::string(dir) + "." +
                                             std::to_string(layer_);
                    const uint8_t* xb =
                        reinterpret_cast<const uint8_t*>(eng_->x.data());
                    if (FILE* fp = std::fopen((base + ".rope").c_str(), "wb")) {
                        std::fwrite(xb + t.x_words * sizeof(uint16_t), 1,
                                    attn_layout::ROPE_DUMP_WORDS * sizeof(uint16_t), fp);
                        std::fclose(fp);
                    }
                    cache4_.sync_from_device();
                    const uint8_t* bo = reinterpret_cast<const uint8_t*>(cache4_.data());
                    const int g = seen_ / 16;
                    if (FILE* fp = std::fopen((base + ".plane").c_str(), "wb")) {
                        for (int plane = 0; plane < 2; plane++)
                            for (int gg = 0; gg < 2; gg++) {
                                const size_t off = (plane ? t.p4.v_plane : t.p4.k_plane) +
                                                   (size_t)(g + gg) * qwen38::tq4::PLANE4_GROUP_BYTES;
                                std::fwrite(bo + off, 1,
                                            qwen38::tq4::PLANE4_GROUP_BYTES, fp);
                            }
                        std::fclose(fp);
                    }
                    if (FILE* fp = std::fopen((base + ".meta").c_str(), "w")) {
                        std::fprintf(fp, "ctx %d n %d group %d\n", seen_, n, g);
                        std::fclose(fp);
                    }
                }
            }
            const bf16* out = eng_->x.data() + t.h2_offset;
            if (const char* hd = std::getenv("FLM_PLANE4_DUMP_H2")) {
                // Per-layer output of this pass, for an A/B of two builds on the
                // same prompt (plane4 against the 16-bit slot path).
                const std::string fn = std::string(hd) + ".L" +
                    std::to_string(layer_) + ".ctx" + std::to_string(seen_);
                if (FILE* fp = std::fopen(fn.c_str(), "wb")) {
                    std::fwrite(out, sizeof(bf16), (size_t)n * D, fp);
                    std::fclose(fp);
                }
            }
            float* yi = y + (size_t)base * D;
            DPROF_V(attn_widen_us, q38simd::bf16_to_f32(yi, out, (size_t)n * D));

            seen_ += n;
        }
    }

    /// Cursor only, like cpu_ref::attention_layer::reset(). Rows above the
    /// cursor are streamed by the replay but never read, so the stale context
    /// costs nothing -- it is the same state a rejected draft leaves behind.
    void reset() override { seen_ = 0; }

    int  tokens_seen()       const override { return seen_; }
    bool is_full_attention() const override { return true; }

    /// Grow the cache, keeping every byte it holds.
    ///
    /// **Two copies, not one.** Growing changes the plane pitch, so the v plane
    /// moves: a flat prefix copy would land the whole of v on top of the new k
    /// plane's tail and leave v itself zero. Each plane is carried separately,
    /// and each has to be carried whole rather than just [0, seen_) -- the
    /// replay streams up to the L_CHUNK boundary above the cursor, and those
    /// rows move the result at 1e-8.
    void set_max_length(int max_len) override {
        if (max_len < seen_)
            throw std::runtime_error("npu_attn_layer::set_max_length(" +
                                     std::to_string(max_len) + ") is below the " +
                                     std::to_string(seen_) + " rows already cached");

        // The widths do not change across a grow, only the pitch -- and the old
        // pitch must come from this layer's own state, not eng_->t: the layers
        // run this loop one after another and only the first calls grow(), so
        // for layers 2..16 the shared layout is already the new one.
        const size_t DKV = (size_t)eng_->t.DK;
        const size_t old_plane = plane_rows_;
        const bool was_packed = packed_;

        eng_->grow(max_len);                     // the sequence first; it owns MAX_L
        const attn_layout& t = eng_->t;
        const size_t new_plane = t.plane_rows();
        if (new_plane == old_plane) {
            plane_rows_ = new_plane;
            return;
        }

        const size_t rows = std::min(old_plane, new_plane);   // grow() never shrinks
        if (!t.plane4) {
            // Slot format: K rows then V rows in one bf16 BO. Each plane is
            // carried separately because growing moves where V begins. Build
            // and fill the new BO before the move assignment releases the old
            // one (an XRT buffer copy is a non-owning view).
            cache_.sync_from_device();
            buffer<bf16> new_cache =
                eng_->app.create_bo_buffer<bf16>(t.kv_cache_size);
            new_cache.memset((bf16)0);
            std::memcpy(new_cache.data() + t.k_at(0),
                        cache_.data() + 0, rows * DKV * sizeof(bf16));
            std::memcpy(new_cache.data() + t.v_at(0),
                        cache_.data() + old_plane * DKV,
                        rows * DKV * sizeof(bf16));
            new_cache.sync_to_device();
            cache_ = std::move(new_cache);
            plane_rows_ = new_plane;
            return;
        }

        // Plane4: carry whichever copy is the truth into the layout at the new
        // pitch. A packed cache is migrated plane-to-plane (copy each key's
        // codes and RMS slot under the new v_plane pitch) with no bf16 staging
        // round trip; a bf16 staging cache keeps its rows as the truth so the
        // next prefill append does not pay a quantisation round trip.
        if (was_packed) {
            const qwen38::tq4::plane4_layout old_p4 =
                qwen38::tq4::plane4_layout::build(old_plane);
            buffer<bf16> new_plane =
                eng_->app.create_bo_buffer<bf16>(t.plane4_words());
            new_plane.memset((bf16)0);
            if (rows > 0) {
                cache4_.sync_from_device();
                const uint8_t* old_bo =
                    reinterpret_cast<const uint8_t*>(cache4_.data());
                uint8_t* new_bo = reinterpret_cast<uint8_t*>(new_plane.data());
                for (int r = 0; r < (int)rows; r++)
                    for (int h = 0; h < qwen38::tq4::PLANE4_HEADS; h++) {
                        std::memcpy(new_bo + t.p4.k_code_at(r, h),
                                    old_bo + old_p4.k_code_at(r, h),
                                    qwen38::tq4::PLANE4_CODE_BYTES);
                        qwen38::tq4::store_rms16(
                            new_bo + t.p4.k_rms_at(r, h),
                            qwen38::tq4::load_rms16(old_bo + old_p4.k_rms_at(r, h)));
                        std::memcpy(new_bo + t.p4.v_code_at(r, h),
                                    old_bo + old_p4.v_code_at(r, h),
                                    qwen38::tq4::PLANE4_CODE_BYTES);
                        qwen38::tq4::store_rms16(
                            new_bo + t.p4.v_rms_at(r, h),
                            qwen38::tq4::load_rms16(old_bo + old_p4.v_rms_at(r, h)));
                    }
            }
            new_plane.sync_to_device();
            cache4_ = std::move(new_plane);
            _release_staging();
            plane_rows_ = t.plane_rows();
            packed_ = true;
            return;
        }
        buffer<bf16> new_cache = eng_->app.create_bo_buffer<bf16>(t.kv_cache_size);
        new_cache.memset((bf16)0);
        cache_.sync_from_device();
        std::memcpy(new_cache.data() + t.k_at(0),
                    cache_.data() + 0, rows * DKV * sizeof(bf16));
        std::memcpy(new_cache.data() + t.v_at(0),
                    cache_.data() + old_plane * DKV,
                    rows * DKV * sizeof(bf16));
        cache_ = std::move(new_cache);
        cache_.sync_to_device();
        cache4_ = eng_->app.create_bo_buffer<bf16>(t.plane4_words());
        cache4_.memset((bf16)0);
        cache4_.sync_to_device();
        plane_rows_ = new_plane;
        packed_ = false;
    }

    // ---- state -------------------------------------------------------------
    /// The whole shadow is the cursor: rows above it are streamed by the replay
    /// but never read, so a rejected draft needs nothing cleared.
    size_t state_bytes() const override { return sizeof(int); }

    void save_state(qwen38::state_slot slot) override {
        cursor_[qwen38::slot_index(slot)] = seen_;
        _mark_saved(slot);
    }
    void restore_state(qwen38::state_slot slot) override {
        _check_saved(slot, "npu_attn_layer");
        seen_ = cursor_[qwen38::slot_index(slot)];
    }

    // ---- a state kept outside the layer (see decoder_layer::export_blob) ---
    size_t blob_bytes() const override { return sizeof(int); }
    void export_blob(void* dst) override { std::memcpy(dst, &seen_, sizeof(int)); }
    void import_blob(const void* src) override { std::memcpy(&seen_, src, sizeof(int)); }

    int kv_row_width() const override { return (int)eng_->t.DK; }

    /// K/V rows [from, to) as dense bf16 rows: token r's k is at (r - from) * DK
    /// and its v likewise, so the planes are independent of MAX_L once the rows
    /// are out.
    ///
    /// **The snapshot ABI is bf16 for both cache formats** (see the class
    /// comment): the prefill core and the MTP/prefill attention ops read bf16,
    /// and a 4-bit snapshot would need a second cache format in the server for
    /// a 4x storage win whose cost is a re-quantisation on every save. So
    /// `packed_` does not change here -- when this returns, the plane is still
    /// the truth for a plane4 cache.
    void read_rows(int from, int to, void* k, void* v) override {
        const attn_layout& t = eng_->t;
        const size_t DKV = (size_t)t.DK;
        if (from < 0 || to < from || to > (int)t.plane_rows())
            throw std::runtime_error("npu_attn_layer::read_rows: rows past the cache");
        if (t.plane4 && packed_) {
            // Decode exactly the requested rows. to_bf16() would unpack the
            // whole plane and clear packed_, so forward() would re-pack all of
            // it: two full plane passes per layer per save, and the untouched
            // prefix re-quantised from an already dequantised copy. The batch
            // helpers take (t0, n) for exactly this.
            cache4_.sync_from_device();
            const uint8_t* bo = reinterpret_cast<const uint8_t*>(cache4_.data());
            const int n = to - from;
            qwen38::tq4::unpack_plane_bf16(
                t.p4, bo, n, tq4_cb, reinterpret_cast<uint16_t*>(k), from);
            qwen38::tq4::unpack_plane_v_bf16(
                t.p4, bo, n, tq4_cb, reinterpret_cast<uint16_t*>(v), from);
            return;
        }
        // Slot format: a raw row IS the packed row, so pack the prefix (O(1)
        // when already packed) and read it out. Plane4 with the staging
        // current is the same row copy: the staging already holds bf16.
        if (!t.plane4) to_packed();
        else _ensure_staging();
        cache_.sync_from_device();
        for (int r = from; r < to; r++) {
            std::memcpy(static_cast<bf16*>(k) + (size_t)(r - from) * DKV, cache_.data() + t.k_at(r), DKV * sizeof(bf16));
            std::memcpy(static_cast<bf16*>(v) + (size_t)(r - from) * DKV, cache_.data() + t.v_at(r), DKV * sizeof(bf16));
        }
    }
    void write_rows(int from, int to, const void* k, const void* v) override {
        const attn_layout& t = eng_->t;
        if (from < 0 || to > (int)t.plane_rows() || to < from)
            throw std::runtime_error("npu_attn_layer::write_rows: rows past the cache");
        const size_t DKV = (size_t)t.DK;
        if (!t.plane4) {
            // Slot format: a raw snapshot row IS the packed row. A partial
            // restore can land on a hybrid cache that is still bf16, so pack
            // the untouched prefix first -- then the snapshot rows slot in and
            // the whole plane is one format.
            to_packed();
            cache_.sync_from_device();
            for (int r = from; r < to; r++) {
                std::memcpy(cache_.data() + t.k_at(r), static_cast<const bf16*>(k) + (size_t)(r - from) * DKV, DKV * sizeof(bf16));
                std::memcpy(cache_.data() + t.v_at(r), static_cast<const bf16*>(v) + (size_t)(r - from) * DKV, DKV * sizeof(bf16));
            }
            cache_.sync_to_device();
            if (qwen38::tq4::enabled()) packed_ = true;
            return;
        }
        // Plane4: the plane is the truth, so `packed_` stays true and nothing
        // is unpacked. to_packed() covers the untouched prefix [0, seen_) --
        // O(1) when the plane is already current, one pass when a prefill left
        // bf16 rows -- and the snapshot rows are packed straight into
        // [from, to) of the plane. No to_bf16(): that would put back exactly
        // the rows just packed and make forward() quantise the whole prefix a
        // second time, which is the silent drift on every restore (and two full
        // passes per layer) this path exists to avoid.
        //
        // The staging plane is stale and released (as in to_packed()). Every
        // reader consults `packed_` (see the class comment); the prefill phase
        // switch calls to_bf16(), which re-creates it from the plane, before the
        // next bf16 append.
        //
        // The prefix must already exist in the packed plane: to_packed() only
        // proves [0, seen_), and writing a suffix beyond the cursor would
        // leave an unwritten gap between the two.
        if (from > seen_)
            throw std::runtime_error("npu_attn_layer::write_rows: from row " +
                                     std::to_string(from) +
                                     " is past the cached prefix " +
                                     std::to_string(seen_));
        to_packed();
        // The device may have appended rows since the last host sync (e.g. a
        // verify pass ended before this restore), so pull the plane first:
        // sync_to_device() below writes the whole BO and would otherwise
        // overwrite rows [0, from) with a stale host copy.
        cache4_.sync_from_device();
        uint8_t* bo = reinterpret_cast<uint8_t*>(cache4_.data());
        const int n = to - from;
        qwen38::tq4::pack_plane_bf16(t.p4, static_cast<const uint16_t*>(k), n,
                                     tq4_seed, tq4_cb, bo, from);
        qwen38::tq4::pack_plane_v_bf16(t.p4, static_cast<const uint16_t*>(v), n,
                                       tq4_seed, tq4_cb, bo, from);
        cache4_.sync_to_device();
        // Also when to_packed() had no prefix to pack (seen_ == 0): the plane
        // now holds exactly the rows this call wrote. The staging is stale and
        // can be released, just as to_packed() does.
        if (qwen38::tq4::enabled()) {
            packed_ = true;
            _release_staging();
        }
        if (to > seen_) seen_ = to;
    }
    void zero_rows(int from, int to) override {
        const attn_layout& t = eng_->t;
        const int rows = (int)t.plane_rows();
        if (from < 0) from = 0;
        if (to > rows) to = rows;
        if (from >= to) return;
        if (t.plane4 && packed_) {
            // Zero the 4-bit rows directly: 0 code + 0 rms decodes to zero, so
            // there is no reason to unpack the whole plane for this.  The rms
            // sits inside the same 16-key group as the codes (Fix A), but the
            // zeros are per key either way.
            cache4_.sync_from_device();
            uint8_t* bo = reinterpret_cast<uint8_t*>(cache4_.data());
            for (int r = from; r < to; r++) {
                for (int h = 0; h < qwen38::tq4::PLANE4_HEADS; h++) {
                    std::memset(bo + t.p4.k_code_at(r, h), 0,
                                qwen38::tq4::PLANE4_CODE_BYTES);
                    std::memset(bo + t.p4.v_code_at(r, h), 0,
                                qwen38::tq4::PLANE4_CODE_BYTES);
                    qwen38::tq4::store_rms16(bo + t.p4.k_rms_at(r, h), 0);
                    qwen38::tq4::store_rms16(bo + t.p4.v_rms_at(r, h), 0);
                }
            }
            cache4_.sync_to_device();
            return;
        }
        if (t.plane4) _ensure_staging();
        cache_.sync_from_device();
        std::memset(cache_.data() + t.k_at(from), 0, (size_t)(to - from) * (size_t)t.DK * sizeof(bf16));
        std::memset(cache_.data() + t.v_at(from), 0, (size_t)(to - from) * (size_t)t.DK * sizeof(bf16));
        cache_.sync_to_device();
    }

    /// Keeping the accepted rows costs nothing: the device appended all
    /// `L_TOKENS` of them to the cache BO and the accepted ones were computed
    /// against exactly the causal prefix they will be read with. Rows above the
    /// new cursor stay where they are, which is the same stale context a
    /// rejected draft already leaves behind.
    void commit_prefix(qwen38::state_slot slot, int accept_len) override {
        _check_saved(slot, "npu_attn_layer");
        seen_ = cursor_[qwen38::slot_index(slot)] + accept_len;
    }
    bool can_commit_prefix() const override { return true; }

    // ---- testing -----------------------------------------------------------
    /// Seed the cache from cpu_ref::attention_layer::cache_k() / cache_v(),
    /// fp32 [max_len][DKV]. Real keys, correlated with the queries that will
    /// read them -- random ones put all the softmax mass on the appended row
    /// and make the replay untestable.
    void mirror_from_cpu(const std::vector<float>& k, const std::vector<float>& v,
                         int n) {
        const attn_layout& t = eng_->t;
        const size_t DKV = (size_t)t.DK;
        if (n < 0 || n > t.MAX_L)
            throw std::runtime_error("npu_attn_layer::mirror_from_cpu: n out of range");
        if (k.size() < (size_t)n * DKV || v.size() < (size_t)n * DKV)
            throw std::runtime_error("npu_attn_layer::mirror_from_cpu: short cache");

        if (t.plane4) _ensure_staging();
        for (int r = 0; r < n; r++) {          // row by row: the source is planar
            q38simd::f32_to_bf16(cache_.data() + t.k_at(r),
                                 k.data() + (size_t)r * DKV, DKV);
            q38simd::f32_to_bf16(cache_.data() + t.v_at(r),
                                 v.data() + (size_t)r * DKV, DKV);
        }
        cache_.sync_to_device();
        // Plane4: the staging plane was rewritten, so the 4-bit copy is stale
        // and the next forward() must repack. (Slot format: raw rows ARE the
        // packed rows, so `packed_` stays whatever it was.)
        if (t.plane4) packed_ = false;
        seen_ = n;
    }

    /// Incremental plane4 append: pack rows [seen_, seen_+n) straight into
    /// `cache4_` at their group/chunk/row addresses, including a `seen_ % 16`
    /// offset and a partial 16-key tail. Only the affected byte ranges are
    /// synced, so rows the device wrote earlier are never overwritten from a
    /// stale host copy. Leaves `packed_ == true`.
    void append_rows_plane4(const float* k, const float* v, int n) {
        const attn_layout& t = eng_->t;
        if (!t.plane4)
            throw std::runtime_error(
                "npu_attn_layer::append_rows_plane4: the layout has no plane4");
        if (n < 0 || seen_ + n > t.MAX_L)
            throw std::runtime_error(
                "npu_attn_layer::append_rows_plane4: " + std::to_string(n) +
                " rows at cursor " + std::to_string(seen_) + " passes MAX_L " +
                std::to_string(t.MAX_L));
        if (cache4_.size() != t.plane4_words())
            throw std::runtime_error(
                "npu_attn_layer::append_rows_plane4: the 4-bit plane BO was not resized");
        const int base_row = seen_;
        if (n > 0) {
            const size_t DKV = (size_t)t.DK;
            const int H = (int)(DKV / (size_t)t.DH);
            std::vector<std::pair<size_t, size_t>> ranges;
            ranges.reserve((size_t)n * (size_t)H * 8);
            auto add_range = [&ranges](size_t off, size_t len) {
                ranges.emplace_back(off, off + len);
            };
            for (int r = 0; r < n; r++) {
                const int tr = base_row + r;
                for (int h = 0; h < H; h++) {
                    add_range(t.p4.k_code_at(tr, h), qwen38::tq4::PLANE4_CODE_BYTES);
                    add_range(t.p4.k_rms_at(tr, h), qwen38::tq4::PLANE4_RMS_KEY_STRIDE);
                    add_range(t.p4.v_code_at(tr, h), qwen38::tq4::PLANE4_CODE_BYTES);
                    add_range(t.p4.v_rms_at(tr, h), qwen38::tq4::PLANE4_RMS_KEY_STRIDE);
                }
            }
            std::sort(ranges.begin(), ranges.end());
            std::vector<std::pair<size_t, size_t>> merged;
            for (const auto& iv : ranges) {
                if (!merged.empty() && iv.first <= merged.back().second)
                    merged.back().second = std::max(merged.back().second, iv.second);
                else
                    merged.push_back(iv);
            }
            // Bring the affected cache lines up to date first: a 4-byte RMS
            // slot shares a line with neighbouring keys, so writing from a
            // stale host mapping and flushing would clobber device rows.
            for (const auto& iv : merged)
                cache4_.sync_range_from_device_exact(iv.first, iv.second - iv.first);
            uint8_t* bo = reinterpret_cast<uint8_t*>(cache4_.data());
            for (int r = 0; r < n; r++) {
                const int tr = base_row + r;
                const float* kr = k + (size_t)r * DKV;
                const float* vr = v + (size_t)r * DKV;
                for (int h = 0; h < H; h++) {
                    uint8_t* kc = bo + t.p4.k_code_at(tr, h);
                    uint8_t* kb = bo + t.p4.k_rms_at(tr, h);
                    uint8_t* vc = bo + t.p4.v_code_at(tr, h);
                    uint8_t* vb = bo + t.p4.v_rms_at(tr, h);
                    std::memset(kb, 0, qwen38::tq4::PLANE4_RMS_KEY_STRIDE);
                    std::memset(vb, 0, qwen38::tq4::PLANE4_RMS_KEY_STRIDE);
                    qwen38::tq4::pack_row_k4(
                        kr + (size_t)h * t.DH, tq4_seed, tq4_cb, kc,
                        reinterpret_cast<uint16_t*>(kb));
                    qwen38::tq4::pack_row_v4(
                        vr + (size_t)h * t.DH, tq4_seed, tq4_cb, vc,
                        reinterpret_cast<uint16_t*>(vb));
                }
            }
            for (const auto& iv : merged)
                cache4_.sync_range_to_device_exact(iv.first, iv.second - iv.first);
        }
        packed_ = true;
        seen_ = base_row + n;
    }

    /// Append `n` CPU-computed k/v rows at the current cursor and advance it.
    ///
    /// `mirror_from_cpu` relative to the cursor rather than absolute, and it is
    /// what lets one cache and one cursor serve both paths: the prefill
    /// attention core (`prefill/npu/prefill_attn_op.hpp`) computes its own
    /// projections and RoPE on the CPU, writes the rows here, and then hands
    /// `cache()` straight to `attn.xclbin`. A later verify pass on the same
    /// layer reads them through the same accessors and cannot tell which path
    /// wrote them.
    ///
    /// The rows are post-norm and post-RoPE -- `cpu_ref::attention_layer`'s
    /// `cache_k()` layout, not raw projections -- packed [n][DK] each.
    ///
    /// Not part of any dispatch; the device's own append is unaffected.
    void append_rows(const float* k, const float* v, int n) {
        const attn_layout& t = eng_->t;
        const size_t DKV = (size_t)t.DK;
        if (n < 0 || seen_ + n > t.MAX_L)
            throw std::runtime_error(
                "npu_attn_layer::append_rows: " + std::to_string(n) +
                " rows at cursor " + std::to_string(seen_) + " passes MAX_L " +
                std::to_string(t.MAX_L));
        // Direct plane4: while the 4-bit plane is the truth, an append writes
        // there and never materialises the 4x bf16 staging. The bf16 staging
        // path below remains for the long-prefill core (L > 8), where
        // _prefill_with_mm() deliberately makes the staging current first.
        if (t.plane4 && eng_->direct_plane4 && packed_) {
            append_rows_plane4(k, v, n);
            return;
        }
        const int base_row = seen_;
        // The prefill path calls this once per layer per window with n = L, so
        // it is 16 x L x 2048 conversions and wants the vectorised loop; the
        // verify path's n is 1..4 and takes the same code harmlessly.
        //
        // TQ4: the prefill kernel reads packed slots, the verify/decode kernel
        // reads bf16. Only the prefill module sets tq4_write_ (see
        // layer_stack::set_tq4_write), so a verify append stays bf16.
        //
        // Plane4 never writes slots here: its prefill core is the BASE bf16
        // build (the plane4 verify kernel is not a slot reader), so the rows
        // stay bf16 in the staging BO and to_packed() compresses the plane once,
        // after the last prefill window.
        const bool slot_write = tq4_write_ && qwen38::tq4::enabled() && !t.plane4;
        bool set_packed = false;
        if (slot_write) {
            const int H = (int)(DKV / (size_t)t.DH);
            for (int r = 0; r < n; r++)
                for (int h = 0; h < H; h++) {
                    const float rk = qwen38::tq4::pack_row(
                        k + (size_t)r * DKV + (size_t)h * t.DH, tq4_seed, tq4_cb,
                        (uint8_t*)(cache_.data() + t.k_at(base_row + r) +
                                   (size_t)h * t.DH));
                    const float rv = qwen38::tq4::pack_row_v(
                        v + (size_t)r * DKV + (size_t)h * t.DH, tq4_seed,
                        tq4_cb,
                        (uint8_t*)(cache_.data() + t.v_at(base_row + r) +
                                   (size_t)h * t.DH));
                    static const bool log_rms =
                        std::getenv("FLM_TQ4_LOG") != nullptr;
                    if (log_rms && base_row == 0 && r == 0 && h == 0)
                        std::cout << "[tq4] layer " << layer_ << " rms k=" << rk
                                  << " v=" << rv << "\n";
                }
            set_packed = true;
        } else {
            // A bf16 append into a packed plane would leave the cache in two
            // formats under one flag; unpack first so the whole plane is bf16.
            // to_bf16() re-creates the staging on plane4; _ensure_staging() is
            // the belt-and-braces for a released/never-allocated staging BO.
            if (packed_) to_bf16();
            if (t.plane4) _ensure_staging();
            for (int r = 0; r < n; r++) {
                q38simd::f32_to_bf16(cache_.data() + t.k_at(base_row + r),
                                     k + (size_t)r * DKV, DKV);
                q38simd::f32_to_bf16(cache_.data() + t.v_at(base_row + r),
                                     v + (size_t)r * DKV, DKV);
            }
            packed_ = false;
        }
        if (n > 0) {
            const size_t row_bytes = (size_t)DKV * sizeof(bf16);
            cache_.sync_range_to_device_exact((size_t)t.k_at(base_row) * sizeof(bf16),
                                              (size_t)n * row_bytes);
            cache_.sync_range_to_device_exact((size_t)t.v_at(base_row) * sizeof(bf16),
                                              (size_t)n * row_bytes);
        }
        // Publish the packed state only after the BO upload succeeds.
        if (set_packed) packed_ = true;
        seen_ = base_row + n;
    }

    /// TQ4 phase switches. The prefill core reads slots, the verify/decode
    /// kernels read bf16; both transitions are idempotent and cost O(seen_),
    /// so they only run when the phase actually changes.
    void set_tq4_write(bool on) { tq4_write_ = on; }

    /// FLM_PLANE4_DUMP_ROWS: compare this layer's appended rows with the CPU
    /// reference's k/v for the same pass. One shot, debug only.
    void set_debug_half(cpu_ref::attention_layer* h) { debug_half_ = h; }

    /// Repack the bf16 cache rows into TQ4 slots (before a prefill dispatch).
    void to_packed() {
        if (!qwen38::tq4::enabled() || packed_) return;
        const attn_layout& t = eng_->t;
        if (seen_ == 0) {
            if (t.plane4) {
                // An empty staging still leaves the plane as the truth; zero
                // any rows from a previous context so a later verify append
                // cannot be mixed with stale plane data.
                cache4_.memset((bf16)0);
                cache4_.sync_to_device();
                packed_ = true;
                _release_staging();
            }
            return;
        }
        const size_t DKV = (size_t)t.DK;
        const int H = (int)(DKV / (size_t)t.DH);
        if (t.plane4) {
            // **Staging -> 4-bit plane.**  The staging plane's rows are
            // contiguous (k_at(t) = t * DK), so the whole K plane is one row
            // array and the v plane the next; pack_plane_* walks them with
            // OpenMP.  This is the single O(seen) compress of a prompt: ~1 s
            // at 8.4k, paid once, right before the first verify dispatch.
            _ensure_staging();
            cache_.sync_from_device();
            uint8_t* bo = reinterpret_cast<uint8_t*>(cache4_.data());
            qwen38::tq4::pack_plane_bf16(
                t.p4, reinterpret_cast<const uint16_t*>(cache_.data() + t.k_at(0)),
                seen_, tq4_seed, tq4_cb, bo);
            qwen38::tq4::pack_plane_v_bf16(
                t.p4, reinterpret_cast<const uint16_t*>(cache_.data() + t.v_at(0)),
                seen_, tq4_seed, tq4_cb, bo);
            cache4_.sync_to_device();
            packed_ = true;
            // The plane is now the truth: drop the 4x-larger bf16 staging BO
            // until a bf16 consumer (prefill after decode, to_bf16, a snapshot
            // write, a grow) calls _ensure_staging()/to_bf16().
            _release_staging();
            return;
        }
        cache_.sync_from_device();
        // Rows are independent and this runs once per prompt (the lazy pack
        // before the first verify), so it is the one place the serial host
        // pack cannot hide behind an NPU dispatch. OpenMP over rows: 8.4k
        // rows go from ~9 s to ~1 s, which is what keeps the bf16-prefill
        // hybrid at the base model's prefill rate.
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < seen_; r++)
            for (int plane = 0; plane < 2; plane++) {
                bf16* row = cache_.data() + (plane ? t.v_at(r) : t.k_at(r));
                for (int h = 0; h < H; h++) {
                    float vv[256];
                    for (int c = 0; c < t.DH; c++)
                        vv[c] = (float)row[(size_t)h * t.DH + c];
                    if (plane == 0)
                        qwen38::tq4::pack_row(
                            vv, tq4_seed, tq4_cb,
                            (uint8_t*)(row + (size_t)h * t.DH));
                    else
                        qwen38::tq4::pack_row_v(
                            vv, tq4_seed, tq4_cb,
                            (uint8_t*)(row + (size_t)h * t.DH));
                }
            }
        cache_.sync_to_device();
        packed_ = true;
    }

    /// Dequantise the packed cache back to bf16 (before a verify dispatch).
    void to_bf16() {
        const attn_layout& t = eng_->t;
        const size_t DKV = (size_t)t.DK;
        const int H = (int)(DKV / (size_t)t.DH);
        if (t.plane4) {
            // The staging BO may have been released after to_packed() (the
            // steady state between phases), or never allocated (lazy ctor);
            // recreate it at the current pitch. 4x the 4-bit plane, which is
            // why the plan keeps this transition out of the steady state.
            _ensure_staging();
            if (!packed_) return;
            if (seen_ == 0) {
                // Nothing in the plane; the freshly zeroed staging is now the
                // truth so the next bf16 append/prefill starts from row 0.
                packed_ = false;
                return;
            }
            cache4_.sync_from_device();
            const uint8_t* bo = reinterpret_cast<const uint8_t*>(cache4_.data());
            qwen38::tq4::unpack_plane_bf16(
                t.p4, bo, seen_, tq4_cb,
                reinterpret_cast<uint16_t*>(cache_.data() + t.k_at(0)));
            qwen38::tq4::unpack_plane_v_bf16(
                t.p4, bo, seen_, tq4_cb,
                reinterpret_cast<uint16_t*>(cache_.data() + t.v_at(0)));
            cache_.sync_to_device();
            packed_ = false;
            return;
        }
        if (!packed_ || seen_ == 0) return;
        cache_.sync_from_device();
        for (int r = 0; r < seen_; r++)
            for (int plane = 0; plane < 2; plane++) {
                bf16* row = cache_.data() + (plane ? t.v_at(r) : t.k_at(r));
                for (int h = 0; h < H; h++) {
                    float cc[256], rms = 0.0f;
                    if (plane == 0)
                        qwen38::tq4::unpack_row(
                            (const uint8_t*)(row + (size_t)h * t.DH), tq4_cb,
                            cc, &rms);
                    else
                        qwen38::tq4::unpack_row_v(
                            (const uint8_t*)(row + (size_t)h * t.DH), tq4_cb,
                            cc, &rms);
                    qwen38::tq4::from_domain(cc, t.DH, tq4_seed);
                    for (int c = 0; c < t.DH; c++)
                        row[(size_t)h * t.DH + c] = (bf16)(cc[c] * rms);
                }
            }
        cache_.sync_to_device();
        packed_ = false;
    }

    /// Host-side TurboQuant quality probe: quantize K/V rows [base, base+n)
    /// in place and write the reconstruction back as bf16. No dispatch, no
    /// layout change. Off unless FLM_TQ_SIM_BITS=3 or 4. Called by the prefill
    /// path between append_rows() and the attention op (quantize on write),
    /// and by the verify path after a dispatch (the row is exact for its own
    /// query, quantized for every later one -- the usual online KV semantics).
    void quantize_rows(int base, int n) {
        static const int bits = qwen38::tq_sim::env_bits();
        if (bits <= 0 || n <= 0) return;
        const attn_layout& t = eng_->t;
        // Direct plane4: the 4-bit plane is the truth and the decode/verify
        // path must not expand the bf16 staging for a host probe.
        if (t.plane4 && eng_->direct_plane4 && packed_) return;
        // Plane4: the probe lives on the bf16 staging plane; unpack if a
        // previous pass left the 4-bit plane current, and mark it stale so the
        // next dispatch re-packs from the quantized rows.
        if (t.plane4) {
            to_bf16();
            _ensure_staging();
        }
        cache_.sync_from_device();
        for (int r = base; r < base + n; ++r) {
            for (int plane = 0; plane < 2; ++plane) {
                bf16* row = cache_.data() + (plane ? t.v_at(r) : t.k_at(r));
                for (int h = 0; h < t.num_kv_heads; ++h) {
                    const uint32_t seed = 0x9e3779b9u ^
                        static_cast<uint32_t>(layer_ * 131 + h * 17 + plane);
                    qwen38::tq_sim::quantize_vector(row + h * t.DH, t.DH, bits, seed);
                }
            }
        }
        cache_.sync_to_device();
    }

    /// Overwrite this layer's weights with caller-built blobs. For drivers that
    /// want to inject rather than load; forward() never restages.
    void stage(const std::vector<uint8_t>& proj, const std::vector<uint16_t>& rms,
               const std::vector<uint16_t>& qk_norm) {
        if (proj.size() != proj_.size())
            throw std::runtime_error("npu_attn_layer::stage: proj blob is " +
                                     std::to_string(proj.size()) + " B, BO is " +
                                     std::to_string(proj_.size()));
        std::memcpy(proj_.data(), proj.data(), proj.size());
        std::memcpy(reinterpret_cast<uint16_t*>(rms_.data()), rms.data(),
                    rms.size() * sizeof(uint16_t));
        std::memcpy(reinterpret_cast<uint16_t*>(rope_.data()) + eng_->t.rope_w_offset,
                    qk_norm.data(), qk_norm.size() * sizeof(uint16_t));
        proj_.sync_to_device();
        rms_.sync_to_device();
        rope_.sync_to_device();
    }

    /// The k / v rows the last pass appended, L_TOKENS x DK, token-major. The
    /// direct control for the RoPE tile: h2 can look right while k is wrong.
    std::vector<float> read_k(int base) { return _read_plane(0, base, eng_->t.L_TOKENS); }
    std::vector<float> read_v(int base) { return _read_plane(1, base, eng_->t.L_TOKENS); }

    /// The same, for a window the prefill path wrote: n is not L_TOKENS there.
    std::vector<float> read_k(int base, int n) { return _read_plane(0, base, n); }
    std::vector<float> read_v(int base, int n) { return _read_plane(1, base, n); }

    buffer<bf16>& cache() { return cache_; }
    buffer<bf16>& cache4() { return cache4_; }
    size_t plane4_words() const { return eng_->t.plane4_words(); }
    bool packed() const { return packed_; }

    /// This layer's staged projections, for a second bitstream to read.
    ///
    /// `stage_attn_proj_weights` lays them down through
    /// `reorder_cpy(..., vertical_blocks = 2)`, which is the same permutation
    /// `dequant_mm.xclbin`'s own host driver applies -- so
    /// `q38npu::prefill_proj` runs the prefill projections straight out of this
    /// BO at four byte offsets, with nothing restaged and nothing copied. BOs
    /// are device-scoped, so an app over a different xclbin may read it.
    /// See prefill/npu/prefill_proj.hpp for the argument and the invariants it
    /// rests on.
    buffer<u8>& weights() { return proj_; }

    int layer() const { return layer_; }

private:
    /// The bf16 staging BO, (re)allocated if a grow or a release left it at the
    /// wrong pitch. Only plane4 creates and drops it; the other formats keep it
    /// as the one cache.
    void _ensure_staging() {
        const attn_layout& t = eng_->t;
        if (cache_.size() == t.kv_cache_size) return;
        cache_ = eng_->app.create_bo_buffer<bf16>(t.kv_cache_size);
        cache_.memset((bf16)0);
        cache_.sync_to_device();
    }

    /// Drop the plane4 bf16 staging BO once `cache4_` is the truth, so the
    /// layer's KV footprint is the 4-bit format's 1056 B/key instead of
    /// staging + plane (5152 B/key). Never touches the slot/V4 cache, which is
    /// that path's only copy. With FLM_PLANE4_DUMP_ROWS active the staging is
    /// the reference the debug prefill check compares against, so keep it then.
    void _release_staging() {
        if (!eng_->t.plane4 || debug_half_) return;
        cache_ = buffer<bf16>();
    }

    /// \param plane 0 = k, 1 = v. Row by row through k_at / v_at rather than a
    ///        flat run: the rows are contiguous within a plane, but going
    ///        through the accessors is what carries a layout change here.
    std::vector<float> _read_plane(int plane, int base, int n) {
        const attn_layout& t = eng_->t;
        // Plane4 keeps its rows 4-bit; the helper answers in bf16, so unpack
        // first (a test-only path -- one pass, not a dispatch).
        if (t.plane4) {
            to_bf16();
            _ensure_staging();
        }
        cache_.sync_from_device();
        const size_t DKV = (size_t)t.DK;
        std::vector<float> out((size_t)n * DKV);
        for (int r = 0; r < n; r++) {
            const bf16* p = cache_.data()
                          + (plane ? t.v_at(base + r) : t.k_at(base + r));
            for (size_t i = 0; i < DKV; i++) out[(size_t)r * DKV + i] = (float)p[i];
        }
        return out;
    }

    cpu_ref::attention_layer* debug_half_ = nullptr;
    bool         debug_done_ = false;
    int          debug_ref_seen_ = 0;
    bool         debug_prefill_done_ = false;
    bool         debug_plane_done_ = false;
    int          debug_plane_calls_ = 0;
    attn_engine* eng_ = nullptr;
    buffer<u8>   proj_;
    buffer<bf16> rms_;
    buffer<bf16> rope_;
    buffer<bf16> cache_;      ///< bf16 plane: prefill reads it, plane4 stages here
    buffer<bf16> cache4_;     ///< plane4 only: the verify core's 1056 B/key plane
    int          layer_ = 0;
    int          seen_  = 0;
    size_t       plane_rows_ = 0;      ///< this layer's current KV cache pitch (MAX_L)
    bool         tq4_write_ = false;   ///< the next appends feed the TQ4 core
    bool         packed_    = false;   ///< cache_/cache4_ holds TQ4 rows
    std::array<int, qwen38::NUM_STATE_SLOTS> cursor_{};
};

} // namespace q38npu

#endif  // __QWEN3_8MTP_NPU_ATTN_LAYER_HPP__
