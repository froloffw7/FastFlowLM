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
from aie.ir import IntegerAttr, IntegerType
from typing import List
from utils import mlir_context, tile_with_location, connect_dma, connect_port, lock_acquire, lock_release


def attn_cttile(tile: tile_with_location, mctx: mlir_context, nsub: int,
                active_mask: int, head_base: int):
    """One head-parallel plane4 attention core.

    S2MM 0: the sub-pass's four q heads (16 KiB); this CT reads head `row`.
    S2MM 1: the column's plane4 K/V chunks, 16 keys each, ping/pong:
            4096 B transposed codes ([head][db16][key16][8 B]) then 128 B
            RMS ([head][key16][u32]). The kernel selects head `head_base+sp`.
    MM2S 0: this head's bf16 o in 8x8 tiles (only when active_mask != 0).
    """

    ct = tile.tile
    ct_row = tile.row
    ct_col = tile.col

    attn = mctx.attn
    q_ty = mctx.q_ty
    code_ty = mctx.code_ty
    rms_ty = mctx.rms_ty
    scratch_ty = mctx.scratch_ty
    o_ty = mctx.o_ty
    s_ty = mctx.s_ty
    m_ty = mctx.m_ty
    y_ty = mctx.y_ty
    lut_ty = mctx.lut_ty
    pad_ty = mctx.pad_ty

    def bank(buf, b):
        buf.owner.attributes["mem_bank"] = IntegerAttr.get(
            IntegerType.get_signless(32), b)
        return buf

    # Deterministic bank layout (the address pass processes mem_bank buffers
    # in declaration order). It preserves the headpar RTP addresses and puts
    # the LUT pair at the required 64-B aligned addresses in different banks:
    #   bank 0: stack 0..3071, y 3072..11263, o_0 11264..11391,
    #           L_chunks 11392..11423, pad 11424..11455,
    #           lut_ab 11456..11519, rms_0 11520..11647, rms_1 11648..11775
    #   bank 1: q 16384..32767
    #   bank 2: scratch 32768..40959, s 40960..43007, o_1 43008..43135,
    #           window_size 43136..43167
    #   bank 3: code_0 49152..53247, code_1 53248..57343, m 57344..57599,
    #           L_begin 57600..57631, L_valid 57632..57663,
    #           lut_cd 57664..57727
    has_o = active_mask != 0
    q_buffer = bank(aie.buffer(tile = ct, datatype = q_ty,
                               name = f"q_{ct_row}_{ct_col}"), 1)
    code_buffer_0 = bank(aie.buffer(tile = ct, datatype = code_ty,
                                    name = f"code_0_{ct_row}_{ct_col}"), 3)
    code_buffer_1 = bank(aie.buffer(tile = ct, datatype = code_ty,
                                    name = f"code_1_{ct_row}_{ct_col}"), 3)
    m_buffer = bank(aie.buffer(tile = ct, datatype = m_ty,
                               name = f"m_{ct_row}_{ct_col}"), 3)
    L_begin_buffer = bank(aie.buffer(
        tile = ct, datatype = mctx.L_ty,
        name = f"L_begin_attn_core_{ct_row}_{ct_col}",
        use_write_rtp = True), 3)
    L_valid_buffer = bank(aie.buffer(
        tile = ct, datatype = mctx.L_ty,
        name = f"L_valid_attn_core_{ct_row}_{ct_col}",
        use_write_rtp = True), 3)
    lut_cd = bank(aie.buffer(tile = ct, datatype = lut_ty,
                             name = f"lut_cd_{ct_row}_{ct_col}"), 3)
    scratch_buffer = bank(aie.buffer(tile = ct, datatype = scratch_ty,
                                     name = f"scratch_{ct_row}_{ct_col}"), 2)
    s_buffer = bank(aie.buffer(tile = ct, datatype = s_ty,
                               name = f"s_{ct_row}_{ct_col}"), 2)
    o_buffer_1 = bank(aie.buffer(tile = ct, datatype = o_ty,
                                 name = f"o_1_{ct_row}_{ct_col}"), 2)
    window_size_buffer = bank(aie.buffer(
        tile = ct, datatype = mctx.L_ty,
        name = f"window_size_attn_core_{ct_row}_{ct_col}",
        use_write_rtp = True), 2)
    y_buffer = bank(aie.buffer(tile = ct, datatype = y_ty,
                               name = f"y_{ct_row}_{ct_col}"), 0)
    o_buffer_0 = bank(aie.buffer(tile = ct, datatype = o_ty,
                                 name = f"o_0_{ct_row}_{ct_col}"), 0)
    L_chunks_buffer = bank(aie.buffer(
        tile = ct, datatype = mctx.L_ty,
        name = f"L_chunks_attn_core_{ct_row}_{ct_col}",
        use_write_rtp = True), 0)
    pad_lut = bank(aie.buffer(tile = ct, datatype = pad_ty,
                              name = f"pad_lut_{ct_row}_{ct_col}"), 0)
    lut_ab = bank(aie.buffer(tile = ct, datatype = lut_ty,
                             name = f"lut_ab_{ct_row}_{ct_col}"), 0)
    rms_buffer_0 = bank(aie.buffer(tile = ct, datatype = rms_ty,
                                   name = f"rms_0_{ct_row}_{ct_col}"), 0)
    rms_buffer_1 = bank(aie.buffer(tile = ct, datatype = rms_ty,
                                   name = f"rms_1_{ct_row}_{ct_col}"), 0)

    q_prod_lock = aie.lock(ct, lock_id = 0, init = 1)
    q_cons_lock = aie.lock(ct, lock_id = 1, init = 0)
    code_prod_lock = aie.lock(ct, lock_id = 2, init = 2)
    code_cons_lock = aie.lock(ct, lock_id = 3, init = 0)
    o_prod_lock = aie.lock(ct, lock_id = 4, init = 2)
    o_cons_lock = aie.lock(ct, lock_id = 5, init = 0)
    rms_prod_lock = aie.lock(ct, lock_id = 6, init = 2)
    rms_cons_lock = aie.lock(ct, lock_id = 7, init = 0)

    @aie.core(ct, link_with = "attn.o", stack_size = 1024*3)
    def core_body():
        for _ in range_(0xFFFFFFFF):
            attn(o_buffer_0, o_buffer_1, q_buffer,
                 code_buffer_0, code_buffer_1,
                 rms_buffer_0, rms_buffer_1, scratch_buffer,
                 s_buffer, m_buffer, y_buffer,
                 L_begin_buffer, L_chunks_buffer, window_size_buffer,
                 L_valid_buffer, ct_row - 2, nsub, active_mask, head_base,
                 lut_ab, lut_cd)

    @aie.mem(ct)
    def mem_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0,
                           dest=block[1], chain=block[2])

        with block[1]:
            lock_acquire(q_prod_lock, 1)
            aie.dma_bd(q_buffer)
            lock_release(q_cons_lock, 1)
            aie.next_bd(block[1])

        with block[2]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1,
                               dest=block[3], chain=block[7])

        with block[3]:
            lock_acquire(code_prod_lock, 1)
            aie.dma_bd(code_buffer_0)
            lock_release(code_cons_lock, 1)
            aie.next_bd(block[4])

        with block[4]:
            lock_acquire(rms_prod_lock, 1)
            aie.dma_bd(rms_buffer_0)
            lock_release(rms_cons_lock, 1)
            aie.next_bd(block[5])

        with block[5]:
            lock_acquire(code_prod_lock, 1)
            aie.dma_bd(code_buffer_1)
            lock_release(code_cons_lock, 1)
            aie.next_bd(block[6])

        with block[6]:
            lock_acquire(rms_prod_lock, 1)
            aie.dma_bd(rms_buffer_1)
            lock_release(rms_cons_lock, 1)
            aie.next_bd(block[3])

        with block[7]:
            if has_o:
                s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0,
                                   dest=block[8], chain=block[10])
            else:
                aie.EndOp()

        if has_o:
            with block[8]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffer_0)
                lock_release(o_prod_lock, 1)
                aie.next_bd(block[9])

            with block[9]:
                lock_acquire(o_cons_lock, 1)
                aie.dma_bd(o_buffer_1)
                lock_release(o_prod_lock, 1)
                aie.next_bd(block[8])

            with block[10]:
                aie.EndOp()


def attn_memtile_kv(tile: tile_with_location, mctx: mlir_context, n_o_rows: int):
    """Memtile of a plane4 compute column.

    S2MM 0/1: K and V 16-key chunks from the column's shim. Each 4224-B
              chunk is received into a ping/pong buffer: the 4096 B of codes
              are transposed by the S2MM BD into [head][db16][key16][8 B],
              the trailing 128 B of RMS land right after them.
    S2MM 2..: the column's o tiles, one per active CT row, ordered by a lock
              cascade.
    MM2S 0:   8 K chunks then 8 V chunks per 128-key block, broadcast to the
              column's four CTs. One 4224-B BD per chunk; the CT's code/rms
              BDs split each at 4096/128 B.
    MM2S 2:   the assembled o (4 or 2 heads) to the shim.
    """

    mt = tile.tile
    mt_row = tile.row
    mt_col = tile.col

    chunk_ty = mctx.chunk_ty
    o_mem_ty = mctx.o_mem_ty_full if n_o_rows == 4 else mctx.o_mem_ty_half
    lq = mctx.lq
    d = mctx.d

    k_chunk_0 = aie.buffer(tile = mt, datatype = chunk_ty,
                           name = f"k_chunk_0_{mt_row}_{mt_col}")
    k_chunk_1 = aie.buffer(tile = mt, datatype = chunk_ty,
                           name = f"k_chunk_1_{mt_row}_{mt_col}")
    v_chunk_0 = aie.buffer(tile = mt, datatype = chunk_ty,
                           name = f"v_chunk_0_{mt_row}_{mt_col}")
    v_chunk_1 = aie.buffer(tile = mt, datatype = chunk_ty,
                           name = f"v_chunk_1_{mt_row}_{mt_col}")
    o_buffer = aie.buffer(tile = mt, datatype = o_mem_ty,
                          name = f"o_{mt_row}_{mt_col}")

    k_free = aie.lock(mt, lock_id = 0, init = 2)
    k_code_ready = aie.lock(mt, lock_id = 1, init = 0)
    k_ready = aie.lock(mt, lock_id = 2, init = 0)
    v_free = aie.lock(mt, lock_id = 3, init = 2)
    v_code_ready = aie.lock(mt, lock_id = 4, init = 0)
    v_ready = aie.lock(mt, lock_id = 5, init = 0)
    o_free = aie.lock(mt, lock_id = 6, init = 1)
    o_l = [aie.lock(mt, lock_id = 7 + i, init = 0) for i in range(n_o_rows)]
    o_cons = aie.lock(mt, lock_id = 7 + n_o_rows, init = 0)

    # Source stream order is [key 16][head 2][db16 16][byte 8]; this maps it
    # to [head 2][db16 16][key 16][byte 8] inside the 4096-B code half.
    rx_dims = [(16, 8), (2, 2048), (16, 128), (8, 1)]
    o_dims = [(lq // 8, 8 * d), (d // 8, 8), (8, d), (8, 1)]

    b = 1
    k_in_start = b; b += 1
    k_bd = [b, b + 1, b + 2, b + 3]; b += 4
    v_in_start = b; b += 1
    v_bd = [b, b + 1, b + 2, b + 3]; b += 4
    out_start = b; b += 1
    kout_bd = [b + i for i in range(8)]; b += 8
    vout_bd = [b + i for i in range(8)]; b += 8
    o_start, o_bd = [], []
    for r in range(n_o_rows):
        o_start.append(b); o_bd.append(b + 1); b += 2
    oout_start, oout_bd = b, b + 1; b += 2
    end = b

    @aie.memtile_dma(mt)
    def memtile_dma_body(block):
        s0 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 0,
                           dest=block[k_bd[0]], chain=block[v_in_start])

        k_chunks = [k_chunk_0, k_chunk_1]
        with block[k_bd[0]]:
            lock_acquire(k_free, 1)
            aie.dma_bd(k_chunk_0, offset = 0, len = 4096, dimensions = rx_dims)
            lock_release(k_code_ready, 1)
            aie.next_bd(block[k_bd[1]])
        with block[k_bd[1]]:
            lock_acquire(k_code_ready, 1)
            aie.dma_bd(k_chunk_0, offset = 4096, len = 128)
            lock_release(k_ready, 1)
            aie.next_bd(block[k_bd[2]])
        with block[k_bd[2]]:
            lock_acquire(k_free, 1)
            aie.dma_bd(k_chunk_1, offset = 0, len = 4096, dimensions = rx_dims)
            lock_release(k_code_ready, 1)
            aie.next_bd(block[k_bd[3]])
        with block[k_bd[3]]:
            lock_acquire(k_code_ready, 1)
            aie.dma_bd(k_chunk_1, offset = 4096, len = 128)
            lock_release(k_ready, 1)
            aie.next_bd(block[k_bd[0]])

        with block[v_in_start]:
            s1 = aie.dma_start(channel_dir = aie.DMAChannelDir.S2MM, channel_index = 1,
                               dest=block[v_bd[0]], chain=block[out_start])

        with block[v_bd[0]]:
            lock_acquire(v_free, 1)
            aie.dma_bd(v_chunk_0, offset = 0, len = 4096, dimensions = rx_dims)
            lock_release(v_code_ready, 1)
            aie.next_bd(block[v_bd[1]])
        with block[v_bd[1]]:
            lock_acquire(v_code_ready, 1)
            aie.dma_bd(v_chunk_0, offset = 4096, len = 128)
            lock_release(v_ready, 1)
            aie.next_bd(block[v_bd[2]])
        with block[v_bd[2]]:
            lock_acquire(v_free, 1)
            aie.dma_bd(v_chunk_1, offset = 0, len = 4096, dimensions = rx_dims)
            lock_release(v_code_ready, 1)
            aie.next_bd(block[v_bd[3]])
        with block[v_bd[3]]:
            lock_acquire(v_code_ready, 1)
            aie.dma_bd(v_chunk_1, offset = 4096, len = 128)
            lock_release(v_ready, 1)
            aie.next_bd(block[v_bd[0]])

        with block[out_start]:
            s2 = aie.dma_start(channel_dir = aie.DMAChannelDir.MM2S, channel_index = 0,
                               dest=block[kout_bd[0]], chain=block[o_start[0]])

        # 8 K chunks, then 8 V chunks, per 128-key block; ping/pong parity.
        for j in range(8):
            with block[kout_bd[j]]:
                lock_acquire(k_ready, 1)
                aie.dma_bd(k_chunks[j % 2], offset = 0, len = 4224)
                lock_release(k_free, 1)
                if j < 7:
                    aie.next_bd(block[kout_bd[j + 1]])
                else:
                    aie.next_bd(block[vout_bd[0]])

        v_chunks = [v_chunk_0, v_chunk_1]
        for j in range(8):
            with block[vout_bd[j]]:
                lock_acquire(v_ready, 1)
                aie.dma_bd(v_chunks[j % 2], offset = 0, len = 4224)
                lock_release(v_free, 1)
                if j < 7:
                    aie.next_bd(block[vout_bd[j + 1]])
                else:
                    aie.next_bd(block[kout_bd[0]])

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
