# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.

import numpy as np
import sys

from ml_dtypes import bfloat16
from aie.extras.context import mlir_mod_ctx
from aie.extras import types as T
import aie.dialects.aie as aie
import aie.dialects.aiex as aiex
from aie.helpers.dialects.ext.scf import _for as range_
import aie.utils.trace as trace_utils
from aie.utils.trace import MemTilePortEvent, MemTileEvent, PortEvent
from aie.utils.trace_events_enum import CoreEvent, MemEvent, ShimTileEvent, MemTileEvent
from aie.dialects import memref

from utils import dma_mm2s_ch, dma_s2mm_ch, flow_mm2s_ch, flow_s2mm_ch, connect_dma, generate_tile_map, mlir_context
from utils import dma_port, connect_port
from attn_tile import attn_cttile, attn_memtile_kv, attn_memtile_hub


def flow_arch():
    """Head-parallel prefill core for one 8-row verify batch.

    Six compute columns (0,1,2,4,5,6) x four CT rows: one q head per CT, each
    running the lq=8 block loop verbatim over the whole context. Columns 3 and 7
    are q hubs: a hub shim receives one 16 KiB block (four heads x eight rows)
    per (column, sub-pass) and its memtile fans the block out to that column's
    four CTs. A column whose KV head owns only two of its heads runs two
    sub-passes; its other two rows drain the broadcast and write no o.

    Head map (hardware column -> sub-passes as (first head, heads, kv head)):

        0 [0-3]   kv0           4 [12-15] kv2
        1 [4,5]   kv0           5 [16,17] kv2
          [6,7]   kv1             [18,19] kv3
        2 [8-11]  kv1           6 [20-23] kv3

    K and V share the column's shim and memtile: the shim streams the whole
    cache for that KV head in 128-key blocks, the memtile buffers K+V ping/pong
    and broadcasts them to the four CTs.
    """
    dev = aie.AIEDevice.npu2
    total_cols = 8
    total_rows = 4
    d = 256
    lq = 8
    lk = 16
    lk_mt = 128

    # (hardware column, [(first head, head count, kv head), ...])
    columns = [
        (0, [(0, 4, 0)]),
        (1, [(4, 2, 0), (6, 2, 1)]),
        (2, [(8, 4, 1)]),
        (4, [(12, 4, 2)]),
        (5, [(16, 2, 2), (18, 2, 3)]),
        (6, [(20, 4, 3)]),
    ]
    hub_cols = [3, 7]
    hub_members = {3: [0, 1, 2], 7: [4, 5, 6]}

    q_dtype = np.dtype[bfloat16]
    k_dtype = np.dtype[bfloat16]
    v_dtype = np.dtype[bfloat16]
    o_dtype = np.dtype[bfloat16]
    y_dtype = np.dtype[np.float32]

    with mlir_mod_ctx() as ctx:
        @aie.device(dev)
        def device_body():
            IT, MT, CT = generate_tile_map(total_rows + 2, total_cols)

            mctx = mlir_context()
            q_ty = mctx.data_ty('q_ty', (4 * lq, d), q_dtype)
            q_hub_ty = mctx.data_ty('q_hub_ty', (4 * lq, d), q_dtype)
            in_ty = mctx.data_ty('in_ty', (lk, d), k_dtype)
            in_mem_ty = mctx.data_ty('in_mem_ty', (lk_mt * 2, d), k_dtype)
            o_ty = mctx.data_ty('o_ty', (64,), o_dtype)
            o_mem_ty_full = mctx.data_ty('o_mem_ty_full', (4 * lq, d), o_dtype)
            o_mem_ty_half = mctx.data_ty('o_mem_ty_half', (2 * lq, d), o_dtype)
            s_ty = mctx.data_ty('s_ty', (lq, lk_mt), v_dtype)
            m_ty = mctx.data_ty('m_ty', (lq, lk), v_dtype)
            y_ty = mctx.data_ty('y_ty', (lq, d), y_dtype)
            L_ty = mctx.data_ty('L_ty', (8,), np.dtype[np.int32])

            mctx.parameter('lq', lq)
            mctx.parameter('lk', lk)
            mctx.parameter('lk_mt', lk_mt)
            mctx.parameter('d', d)
            mctx.func("attn", [o_ty, o_ty, q_ty, in_ty, in_ty, s_ty, m_ty, y_ty,
                               L_ty, L_ty, L_ty, L_ty, T.i32(), T.i32(), T.i32()])

            for j in range(total_cols):
                memref.global_(f"q_in_{j}", T.memref(4 * lq * d, T.bf16()), sym_visibility = "public")
                memref.global_(f"o_out_{j}", T.memref(4 * lq * d, T.bf16()), sym_visibility = "public")

            attn_core = [[CT[i][j] for j in range(total_cols)] for i in range(total_rows)]

            # RTP buffers exist only where a core reads them.
            compute_cols = [c for c, _ in columns]
            for i in range(total_rows):
                for j in compute_cols:
                    tile = attn_core[i][j]
                    mctx.buffer(f"L_begin_attn_core_{tile.row}_{tile.col}", tile, L_ty, use_write_rtp = True)
                    mctx.buffer(f"L_chunks_attn_core_{tile.row}_{tile.col}", tile, L_ty, use_write_rtp = True)
                    mctx.buffer(f"window_size_attn_core_{tile.row}_{tile.col}", tile, L_ty, use_write_rtp = True)
                    mctx.buffer(f"L_valid_attn_core_{tile.row}_{tile.col}", tile, L_ty, use_write_rtp = True)

            for col, subs in columns:
                nsub = len(subs)
                for i in range(total_rows):
                    mask = 0
                    for sp, (_, nheads, _) in enumerate(subs):
                        if i < nheads:
                            mask |= 1 << sp
                    attn_cttile(attn_core[i][col], mctx, nsub, mask)

            for col, subs in columns:
                n_o_rows = sum(1 for i in range(total_rows)
                               if any(i < nheads for _, nheads, _ in subs))
                attn_memtile_kv(MT[col], mctx, n_o_rows)

            for h in hub_cols:
                attn_memtile_hub(MT[h], mctx,
                                 [(c, len(dict(columns)[c])) for c in hub_members[h]])

            # K/V: the compute column's shim, then its memtile broadcast.
            for col, _ in columns:
                connect_dma(IT[col], MT[col], 0, 0)
                connect_dma(IT[col], MT[col], 1, 1)
                for i in range(total_rows):
                    connect_dma(MT[col], attn_core[i][col], 0, 1)

                # o: only the rows that own heads write.
                r_o = 0
                for i in range(total_rows):
                    if any(i < nheads for _, nheads, _ in dict(columns)[col]):
                        connect_dma(attn_core[i][col], MT[col], 0, 2 + r_o)
                        r_o += 1
                connect_dma(MT[col], IT[col], 2, 0)

            # q hubs: one inbound slice per (column, sub-pass), one MM2S channel
            # per member column.
            for h in hub_cols:
                connect_dma(IT[h], MT[h], 0, 0)
                for mi, c in enumerate(hub_members[h]):
                    for i in range(total_rows):
                        connect_dma(MT[h], attn_core[i][c], mi, 0)

        print(ctx.module)

if __name__ == "__main__":
    flow_arch()
