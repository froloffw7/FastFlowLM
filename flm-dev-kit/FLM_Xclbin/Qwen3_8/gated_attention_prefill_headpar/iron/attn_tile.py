# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.dialects.aie import *
from aie.dialects.aiex import *
from aie.helpers.dialects.ext.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace_events_enum import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from typing import List
from utils import mlir_context, tile_with_location, connect_dma, connect_port, lock_acquire, lock_release


def attn_cttile(tile: tile_with_location, mctx: mlir_context, nsub: int,
                active_mask: int):
    """One head-parallel attention core.

    S2MM 0: the sub-pass's four q heads (16 KiB); this CT reads head `row`.
    S2MM 1: the column's K/V chunks (16 keys each, dim-tile layout), ping/pong.
    MM2S 0: this head's bf16 o in 8x8 tiles (only when active_mask != 0).

    Every CT of a column consumes the same K/V broadcast; rows without a head in
    a two-head sub-pass still drain it and write nothing.
    """

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    attn = mctx.attn
    q_ty = mctx.q_ty
    in_ty = mctx.in_ty
    o_ty = mctx.o_ty
    s_ty = mctx.s_ty
    m_ty = mctx.m_ty
    y_ty = mctx.y_ty
    L_begin_buffer = mctx.buffers[f"L_begin_attn_core_{ct_row}_{ct_col}"]
    L_chunks_buffer = mctx.buffers[f"L_chunks_attn_core_{ct_row}_{ct_col}"]
    window_size_buffer = mctx.buffers[f"window_size_attn_core_{ct_row}_{ct_col}"]
    L_valid_buffer = mctx.buffers[f"L_valid_attn_core_{ct_row}_{ct_col}"]

    has_o = active_mask != 0
    q_buffer = aie.buffer(tile = ct, datatype = q_ty, name = f"q_{ct_row}_{ct_col}")
    in_buffer_0 = aie.buffer(tile = ct, datatype = in_ty, name = f"in_0_{ct_row}_{ct_col}")
    in_buffer_1 = aie.buffer(tile = ct, datatype = in_ty, name = f"in_1_{ct_row}_{ct_col}")
    s_buffer = aie.buffer(tile = ct, datatype = s_ty, name = f"s_{ct_row}_{ct_col}")
    m_buffer = aie.buffer(tile = ct, datatype = m_ty, name = f"m_{ct_row}_{ct_col}")
    y_buffer = aie.buffer(tile = ct, datatype = y_ty, name = f"y_{ct_row}_{ct_col}")
    # The buffers exist even without an o channel: the kernel signature is the
    # same for every row and the drain path (active_mask == 0) never touches
    # them.
    o_buffer_0 = aie.buffer(tile = ct, datatype = o_ty, name = f"o_0_{ct_row}_{ct_col}")
    o_buffer_1 = aie.buffer(tile = ct, datatype = o_ty, name = f"o_1_{ct_row}_{ct_col}")

    q_prod_lock = aie.lock(ct, lock_id = 0, init = 1)
    q_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    in_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    in_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)

    @aie.core(ct, link_with = "attn.o", stack_size = 1024*3)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            attn(o_buffer_0, o_buffer_1, q_buffer, in_buffer_0, in_buffer_1,
                 s_buffer, m_buffer, y_buffer,
                 L_begin_buffer, L_chunks_buffer, window_size_buffer,
                 L_valid_buffer, ct_row - 2, nsub, active_mask)

    @aie.mem(ct)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0,
                           dest=block[1], chain=block[3])

        with block[1]:
            lock_acquire(q_prod_lock, 1)
            aie.dma_bd(q_buffer)
            lock_release(q_cons_lock, 1)
            aie.next_bd(block[1])

        with block[3]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1,
                               dest=block[2], chain=block[5])

        with block[2]:
            lock_acquire(in_prod_lock, 1)
            aie.dma_bd(in_buffer_0)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[4])

        with block[4]:
            lock_acquire(in_prod_lock, 1)
            aie.dma_bd(in_buffer_1)
            lock_release(in_cons_lock, 1)
            aie.next_bd(block[2])

        with block[5]:
            if has_o:
                s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0,
                                   dest=block[6], chain=block[8])
            else:
                aie.EndOp()

        if has_o:
            with block[6]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffer_0)
                lock_release(o_prod_lock, 1)
                aie.next_bd(block[7])

            with block[7]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffer_1)
                lock_release(o_prod_lock, 1)
                aie.next_bd(block[6])

            with block[8]:
                aie.EndOp()


def attn_memtile_kv(tile: tile_with_location, mctx: mlir_context, n_o_rows: int):
    """Memtile of a compute column.

    S2MM 0/1: K and V blocks from the column's shim, one descriptor per
              sub-pass. Each 256-row buffer holds K in rows [0,128) and V in
              [128,256); it is freed only after both halves are consumed.
    S2MM 2..: the column's o tiles, one per active CT row (4, or 2 in a
              two-head column), ordered by a lock cascade.
    MM2S 0:   K+V block to the column's four CTs, broadcast.
    MM2S 2:   the assembled o (4 or 2 heads) to the shim, one burst per
              sub-pass; the shim scatters it to [token][head][dim].
    """

    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    in_mem_ty = mctx.in_mem_ty
    o_mem_ty = mctx.o_mem_ty_full if n_o_rows == 4 else mctx.o_mem_ty_half
    lk_mt = mctx.lk_mt
    lk = mctx.lk
    lq = mctx.lq
    d = mctx.d

    in_buffer_0 = aie.buffer(tile = mt, datatype = in_mem_ty, name = f"in_0_{mt_row}_{mt_col}")
    in_buffer_1 = aie.buffer(tile = mt, datatype = in_mem_ty, name = f"in_1_{mt_row}_{mt_col}")
    o_buffer = aie.buffer(tile = mt, datatype = o_mem_ty, name = f"o_{mt_row}_{mt_col}")

    in_prod = aie.lock(mt, lock_id = 0, init = 4)
    in_cons = aie.lock(mt, lock_id = 1, init = 0)
    o_free = aie.lock(mt, lock_id = 2, init = 1)
    o_l = [aie.lock(mt, lock_id = 3 + i, init = 0) for i in range(n_o_rows)]
    o_cons = aie.lock(mt, lock_id = 3 + n_o_rows, init = 0)

    k_dims = [(lk_mt // lk, lk * d), (lk, 8), (32, 128), (8, 1)]
    kv_dims = [(2 * lk_mt // lk, lk * d), (lk, d), (d, 1)]
    o_dims = [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]

    # Block layout: K start + 2 BDs, V start + 2 BDs, broadcast start + 2 BDs,
    # then (o channel start + o BD) per row, then o-out start + BD.
    b = 1
    k_start, k_bd = b, [b + 1, b + 2]; b += 3
    v_start, v_bd = b, [b + 1, b + 2]; b += 3
    bc_start, bc_bd = b, [b + 1, b + 2]; b += 3
    o_start, o_bd = [], []
    for r in range(n_o_rows):
        o_start.append(b); o_bd.append(b + 1); b += 2
    oout_start, oout_bd = b, b + 1; b += 2
    end = b

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0,
                           dest=block[k_bd[0]], chain=block[v_start])

        with block[k_bd[0]]:
            lock_acquire(in_prod, 1)
            aie.dma_bd(in_buffer_0, offset = 0, len = lk_mt * d, dimensions = k_dims)
            lock_release(in_cons, 1)
            aie.next_bd(block[k_bd[1]])

        with block[k_bd[1]]:
            lock_acquire(in_prod, 1)
            aie.dma_bd(in_buffer_1, offset = 0, len = lk_mt * d, dimensions = k_dims)
            lock_release(in_cons, 1)
            aie.next_bd(block[k_bd[0]])

        with block[v_start]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1,
                               dest=block[v_bd[0]], chain=block[bc_start])

        with block[v_bd[0]]:
            lock_acquire(in_prod, 1)
            aie.dma_bd(in_buffer_0, offset = lk_mt * d, len = lk_mt * d, dimensions = k_dims)
            lock_release(in_cons, 1)
            aie.next_bd(block[v_bd[1]])

        with block[v_bd[1]]:
            lock_acquire(in_prod, 1)
            aie.dma_bd(in_buffer_1, offset = lk_mt * d, len = lk_mt * d, dimensions = k_dims)
            lock_release(in_cons, 1)
            aie.next_bd(block[v_bd[0]])

        with block[bc_start]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0,
                               dest=block[bc_bd[0]], chain=block[o_start[0]])

        with block[bc_bd[0]]:
            lock_acquire(in_cons, 2)
            aie.dma_bd(in_buffer_0, offset = 0, len = 2 * lk_mt * d, dimensions = kv_dims)
            lock_release(in_prod, 2)
            aie.next_bd(block[bc_bd[1]])

        with block[bc_bd[1]]:
            lock_acquire(in_cons, 2)
            aie.dma_bd(in_buffer_1, offset = 0, len = 2 * lk_mt * d, dimensions = kv_dims)
            lock_release(in_prod, 2)
            aie.next_bd(block[bc_bd[0]])

        for r in range(n_o_rows):
            with block[o_start[r]]:
                chain = block[o_start[r + 1]] if r + 1 < n_o_rows else block[oout_start]
                s3 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM,
                                   channel_index = 2 + r,
                                   dest=block[o_bd[r]], chain=chain)
            with block[o_bd[r]]:
                lock_acquire(o_free if r == 0 else o_l[r - 1], 1)
                aie.dma_bd(o_buffer, offset = r * lq * d, len = lq * d,
                           dimensions = o_dims)
                lock_release(o_cons if r == n_o_rows - 1 else o_l[r], 1)
                aie.next_bd(block[o_bd[r]])

        with block[oout_start]:
            s4 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 2,
                               dest=block[oout_bd], chain=block[end])

        with block[oout_bd]:
            lock_acquire(o_cons, 1)
            aie.dma_bd(o_buffer, offset = 0, len = n_o_rows * lq * d)
            lock_release(o_free, 1)
            aie.next_bd(block[oout_bd])

        with block[end]:
            aie.EndOp()


def attn_memtile_hub(tile: tile_with_location, mctx: mlir_context,
                     members: List[tuple]):
    """Memtile of a q-hub column (3 and 7).

    S2MM 0: one 16 KiB block per (member column, sub-pass) from the hub's shim.
    MM2S c: member column c's blocks (one per sub-pass) to the four CTs of that
            column; the block reaches all four, each reads its own head slot.
    """

    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    q_hub_ty = mctx.q_hub_ty
    lq = mctx.lq
    d = mctx.d

    blocks = []
    for c, nsub in members:
        for sp in range(nsub):
            blocks.append((c, sp))

    q_buffers = {}
    q_free = {}
    q_ready = {}
    lock_id = 0
    for bk in blocks:
        q_buffers[bk] = aie.buffer(tile = mt, datatype = q_hub_ty,
                                   name = f"q_{mt_row}_{mt_col}_{bk[0]}_{bk[1]}")
        q_free[bk] = aie.lock(mt, lock_id = lock_id, init = 1); lock_id += 1
        q_ready[bk] = aie.lock(mt, lock_id = lock_id, init = 0); lock_id += 1

    nb = len(blocks)
    b = 1
    in_start = b; b += 1
    in_bd = list(range(b, b + nb)); b += nb
    out_start = list(range(b, b + len(members))); b += len(members)
    out_bd = {}
    for mi, (c, nsub) in enumerate(members):
        for sp in range(nsub):
            out_bd[(mi, sp)] = b; b += 1
    end = b

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0,
                           dest=block[in_bd[0]], chain=block[out_start[0]])

        for i, bk in enumerate(blocks):
            with block[in_bd[i]]:
                lock_acquire(q_free[bk], 1)
                aie.dma_bd(q_buffers[bk])
                lock_release(q_ready[bk], 1)
                aie.next_bd(block[in_bd[(i + 1) % nb]])

        for mi, (c, nsub) in enumerate(members):
            with block[out_start[mi]]:
                chain = (block[out_start[mi + 1]] if mi + 1 < len(members)
                         else block[end])
                s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S,
                                   channel_index = mi, dest=block[out_bd[(mi, 0)]],
                                   chain=chain)
            for sp in range(nsub):
                with block[out_bd[(mi, sp)]]:
                    bk = (c, sp)
                    lock_acquire(q_ready[bk], 1)
                    # The CT's q buffer is dim-tile major, exactly as the lq=8
                    # core's broadcast leaves it: `_attn_qk8` reads 8x8 dim
                    # tiles. The block is [head slot][dim block][row][dim % 8];
                    # the hub receives it as [head slot][row][dim] contiguous.
                    aie.dma_bd(q_buffers[bk], offset = 0, len = 4 * lq * d,
                               dimensions = [(4, 8 * d), (d // 8, 8), (lq, d), (8, 1)])
                    lock_release(q_free[bk], 1)
                    aie.next_bd(block[out_bd[(mi, (sp + 1) % nsub)]])

        with block[end]:
            aie.EndOp()
