// Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

/// \file verify/npu/attn_sequence.hpp
/// \brief Instruction sequence for the gated full-attention layer.
///
/// Port of decoding_layer::_gen_sequence() from
/// FLM_Xclbin/Qwen3_8/gated_attention_verify/host, argument for argument: a
/// changed number here changes hardware behaviour, not an API.
///
/// `context_offset` is a parameter because it is baked into the per-token key
/// counts, the replay length and the append address -- the sequence must be
/// rebuilt whenever the cache length changes.
///
/// The constants below are the attention design's floorplan and must not be
/// unified with the delta-net design's (whose xyr_tile is IT3, not IT2).
///
/// Ordering rules. All of these deadlock rather than answer wrongly, which is
/// the good case: a hang points at the sequence, a wrong number points
/// anywhere.
///
///   1. _move_weights() calls are POSITIONAL against proj_main()'s mvms --
///      q|k|v, z, o, up|gate, down, in that order and all present. An mvm with
///      no weights behind it stalls the cores; weights with no mvm to consume
///      them stall the DMA wait inside _move_weights().
///   2. Every read is posted before any weights move: the cores stall on their
///      y locks until the shim is draining.
///   3. The k|v append is waited on, per column, BEFORE the replay is posted --
///      and both sit on the same two shims, because npu_dma_wait does not
///      reach across shim tiles. Without that the CUs attend to stale rows.
///      That wait is the replay's *memory* ordering; the two no longer need to
///      share BD ids for it (see attn_bd below -- they are disjoint).
///   4. o_proj's weight round goes AFTER the replay, and up|gate and down after
///      it, because the x each reduces over does not exist until the stage
///      before it has run. Issuing o's round early is a cycle: the host blocks
///      on a weight round the array cannot consume yet, before posting the
///      replay the array is waiting for.
#ifndef __QWEN3_8MTP_NPU_ATTN_SEQUENCE_HPP__
#define __QWEN3_8MTP_NPU_ATTN_SEQUENCE_HPP__

#include "verify/npu/attn_weights.hpp"

#include "npu_utils/npu_utils.hpp"
#include "typedef.hpp"

#include <cstdint>
#include <string>

namespace q38npu {

// ==========================================================================
// the attention design's floorplan
// ==========================================================================
// From decoding_layer.hpp:109-129.
namespace attn_tiles {

/// The norm tile's shim, column 2: x in on MM2S ch0, both layernorm weight
/// vectors on ch1. Takes the assembled gated row on S2MM ch0 and the post-norm
/// layer output on S2MM ch1.
constexpr npu_tiles xyr_tile = IT2;
/// Column 3's shim: the RoPE weight block in on MM2S ch0. The staging memtile
/// is in this column, directly south of the rms tile.
constexpr npu_tiles attn_tile = IT3;
/// The two attention columns' shims: the replayed context in on MM2S ch0 (k)
/// and ch1 (v), the k|v append back on S2MM ch0.
constexpr npu_tiles attn_col_tiles[2] = {IT4, IT5};
/// The eight attention cores, so the per-token L can be written to each. A CU
/// is a qk core with its kv core directly north of it -- the qk core writes the
/// scores into the kv tile's memory. Getting this pair the wrong way round does
/// not hang; it silently produces zeros.
constexpr npu_tiles attn_qk_tiles[4] = {CT04, CT24, CT05, CT25};
constexpr npu_tiles attn_kv_tiles[4] = {CT14, CT34, CT15, CT35};
/// The four projection columns' shims, in engine order.
constexpr npu_tiles mvm_tiles[4] = {IT0, IT1, IT6, IT7};

/// Positional against the xclbin's five buffer arguments.
constexpr int x_arg_id        = 0;   ///< | x | o | down | h2 |
constexpr int proj_arg_id     = 1;   ///< q4_k projection weights
constexpr int rms_arg_id      = 2;   ///< both layernorm gains
constexpr int rope_arg_id     = 3;   ///< cos|sin per token | q_norm | k_norm
constexpr int kv_cache_arg_id = 4;   ///< | k plane | v plane |

} // namespace attn_tiles

// ==========================================================================
/// **Which shim BD id belongs to whom, on the two attention columns.**
///
/// A shim tile has 16 descriptor ids and they are ONE pool: the host programs
/// them at `0x1D000 + 0x20 * id` with no direction bit, so an S2MM append and
/// an MM2S replay that pick the same id rewrite the same table entry
/// (`npu_instr_utils.hpp:104-122`, `npu_cmd_write_dma.hpp:236-239`). On IT4/IT5
/// the pass has exactly two users -- `_receive_kv_cache` (the append) and
/// `_replay_kv_cache` (the replay); the norm tile, the rope tile, the dump tap
/// and the projection rounds are on other shims, with their own 16.
///
/// A straddling append needs one id per contiguous run -- codes p1, codes p2,
/// and rms head0 p1/p2 + head1 p1/p2 per plane -- and all twelve are pending at
/// once. The replay splits a long context into token-major ranges; two ranges
/// per stream fit the four ids the append leaves:
///
///     append k plane (S2MM)   3 10 5 12 6 14
///     append v plane (S2MM)   4 11 7 15 9 2
///     replay split k (MM2S)   0 8
///     replay split v (MM2S)   1 13
///     replay one-shot (MM2S)  0 1
///
/// **Disjoint by construction**, which the static_assert below pins. The split
/// form used to run four ranges on {0,8,10,12}/{1,9,11,13}: eight ids, four of
/// them (9..12) shared with the append. 12 + 8 > 16, so *no* disjoint
/// allocation existed, and the pass worked only because
/// `gen_attn_layer_seq` waits for the append before posting the replay. That
/// wait is still what orders the replay's reads against the append's writes; it
/// is no longer the only thing keeping a pending descriptor from being
/// reprogrammed, and a future descriptor on these shims has no free id to take
/// -- a compile-time count change, not a silent collision.
///
/// The bf16 path is deliberately not in this map: its append owns only
/// bd_3/bd_4, so ids 8..13 are genuinely free and its four-range split needs
/// no change (`_replay_kv_cache`).
namespace attn_bd {

/// The append, in `append_plane()`'s argument order: codes p1, codes p2, rms
/// head0 p1, rms head0 p2, rms head1 p1, rms head1 p2.
constexpr npu_bd_id append_k_plane[6] = {bd_3, bd_10, bd_5, bd_12, bd_6,  bd_14};
constexpr npu_bd_id append_v_plane[6] = {bd_4, bd_11, bd_7, bd_15, bd_9,  bd_2};

/// The replay's split form: one id per range per stream. A group covers
/// 2 * bd_cap chunks, i.e. 2046 chunks = 32736 rows at the real cap.
constexpr npu_bd_id replay_split_k[2] = {bd_0, bd_8};
constexpr npu_bd_id replay_split_v[2] = {bd_1, bd_13};

constexpr int shim_ids = 16;
/// Counted from the arrays: a fifth run, a fifth range or a dropped id cannot
/// leave the totals below stale.
constexpr int append_ids =
    (int)((sizeof(append_k_plane) + sizeof(append_v_plane)) / sizeof(npu_bd_id));
constexpr int replay_split_ids =
    (int)((sizeof(replay_split_k) + sizeof(replay_split_v)) / sizeof(npu_bd_id));

/// True iff no id is claimed twice, whether by two owners or twice inside one
/// array (two runs still pending on one entry is the same failure).
constexpr bool ids_disjoint() {
    for (int id = 0; id < shim_ids; id++) {
        int owners = 0;
        for (npu_bd_id b : append_k_plane) owners += ((int)b == id);
        for (npu_bd_id b : append_v_plane) owners += ((int)b == id);
        for (npu_bd_id b : replay_split_k) owners += ((int)b == id);
        for (npu_bd_id b : replay_split_v) owners += ((int)b == id);
        if (owners > 1) return false;
    }
    return true;
}

static_assert(append_ids + replay_split_ids <= shim_ids,
              "a shim tile has 16 BD ids: the append and the split replay "
              "together must not exceed them");
static_assert(ids_disjoint(),
              "the append and the split replay share a BD id; the replay would "
              "reprogram a descriptor whose transfer is still pending");

} // namespace attn_bd

// ==========================================================================
/// Where each attention core keeps its per-token key-count array.
///
/// **These are per-build.** They come out of the bitstream's
/// input_with_addresses.mlir and land in xclbins/rtp_addresses.txt; a stale
/// value does not fault, it writes into some other buffer and the run hangs in
/// the wait. There are three verify designs, each with its own pair:
///
///   base    attention_layer.xclbin          qk 57344 / kv 36864
///   TQ4     attention_layer.xclbin (slot)   qk 57408 / kv 36864
///   plane4  attention_layer_plane4.xclbin   qk 43008 / kv 20768
///
/// The "slot" row is the TQ4 build sharing the base file name; layer_stack
/// picks its word when FLM_TQ4_VERIFY is set. The plane4 row has its own file
/// and its own words, selected by FLM_TQ4_PLANE4. They are deliberately NOT
/// the qwen3_5vl header's 53248/53536, which belong to a different design.
/// `rtp_addresses.lock.txt` records the pair CI builds and
/// gated_attention_verify/makefiles/bitstream.mk fails a build whose MLIR
/// disagrees with it, which is what keeps these constants true.
struct attn_rtp_addresses {
    /// Base (bf16) verify build.  The TQ4 verify build adds the two LUT
    /// buffers to each qk tile and shifts this to 57408; layer_stack picks
    /// that value when FLM_TQ4_VERIFY is set.
    uint32_t qk = 57344;   ///< RTP_L_attn_qk_core_{2,4}_{4,5}
    uint32_t kv = 36864;   ///< RTP_L_attn_kv_core_{3,5}_{4,5}

    /// The TQ4 slot build's qk word; its kv stays at the base 36864.
    static constexpr uint32_t tq4_qk = 57408;

    /// The 4-bit plane's verify build (FLM_TQ4_PLANE4=1,
    /// `attention_layer_plane4.xclbin`). Its layout adds the rms streams and
    /// the expand scratch, so both words move. These are the locked constants:
    /// the build gate and the lock file are what keeps them honest.
    static constexpr attn_rtp_addresses plane4() { return {43008, 20768}; }

    /// plane4(), with `FLM_Q38_PLANE4_RTP="<qk>:<kv>"` as a *logged* override
    /// for a locally built xclbin. Unset -- the normal case -- returns the
    /// constants above untouched.
    static attn_rtp_addresses plane4_with_env_override();
};

/// The two pairs this header owns, asserted where they are compiled. A change
/// to either is a change to rtp_addresses.lock.txt and to every engine that
/// hard-codes it; the build gate catches the bitstream, these catch the engine.
namespace attn_rtp_locked {
inline constexpr attn_rtp_addresses base{};
inline constexpr attn_rtp_addresses p4 = attn_rtp_addresses::plane4();
static_assert(base.qk == 57344 && base.kv == 36864,
              "the base verify RTP moved; update rtp_addresses.lock.txt and this pair together");
static_assert(p4.qk == 43008 && p4.kv == 20768,
              "the plane4 verify RTP moved; update rtp_addresses.lock.txt and this pair together");
} // namespace attn_rtp_locked

// ==========================================================================
/// Emit the whole pass into `seq`.
///
/// Must be re-emitted whenever `context_offset` or `t.MAX_L` changes; both are
/// baked into descriptors. npu_app::operator() notices the sequence version
/// changed and re-sets up the kernel, so there is nothing else to do after.
///
/// \param seq             the app's sequence, cleared and rebuilt
/// \param t               layout, already validated by attn_layout::build()
/// \param context_offset  how many keys the cache already holds. Token t of
///                        this pass attends to context_offset + t + 1 of them,
///                        and the new k|v are appended at this offset.
/// \param rtp             the per-build core RTP addresses
void gen_attn_layer_seq(npu_sequence* seq, const attn_layout& t,
                        int context_offset, const attn_rtp_addresses& rtp);

} // namespace q38npu

#endif  // __QWEN3_8MTP_NPU_ATTN_SEQUENCE_HPP__
