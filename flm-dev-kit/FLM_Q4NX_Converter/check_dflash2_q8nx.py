#!/usr/bin/env python3
# Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
# Portions of this file consist of AI-generated content.

"""Dequantize every Q8 tensor of a DFlash2 dflash_weight.q8nx and compare it with the HF checkpoint.

usage: check_dflash2_q8nx.py <hf model.safetensors> <dflash_weight.q8nx> [--max-l2-q8 0.02] [name-substring ...]

The Q4NX Q8 chunk is 8704 B: 8 groups x 32 rows of bf16 scale, then 256 columns x 32 rows
of int8 code in column-major order (parallel_size == 32).  Limits (relative L2): Q8 matrices
<= 0.02 (Q8_0 gives ~0.006), BF16 tensors exact.  Exit 1 on any violation.
"""
import argparse
import sys

import numpy as np
import torch
from safetensors import safe_open

RB, CB, GS = 32, 256, 32     # row block, column block, quantization group
SCALE_BYTES = (CB // GS) * RB * 2
Q8_BYTES = CB * RB + SCALE_BYTES


def _bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def dequant_q8(blob, rows, cols):
    """[rows/32][cols/256][8704 B] Q4NX Q8 chunks -> [rows, cols] fp32."""
    n = (rows // RB) * (cols // CB)
    b = blob.view(torch.uint8).numpy().reshape(n, Q8_BYTES)
    assert b.shape[1] == Q8_BYTES, b.shape
    scales = _bf16(np.ascontiguousarray(b[:, :SCALE_BYTES]).view(np.uint16))
    scales = scales.reshape(n, CB // GS, RB).astype(np.float32)          # [block, group, row]
    codes = b[:, SCALE_BYTES:].view(np.int8).reshape(n, CB, RB)          # [block, col, row]
    # group the columns, then broadcast the group scale over its 32 columns
    g = np.repeat(scales, GS, axis=1)                                    # [block, col, row]
    w = codes.astype(np.float32) * g
    return w.reshape(rows // RB, cols // CB, CB, RB).transpose(0, 3, 1, 2).reshape(rows, cols)


def is_matmul(name):
    return name == "fc.weight" or name.endswith(("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight",
                                                  "gate_proj.weight", "up_proj.weight", "down_proj.weight"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf")
    ap.add_argument("pkg")
    ap.add_argument("--max-l2-q8", type=float, default=0.02)
    ap.add_argument("pats", nargs="*")
    a = ap.parse_args()
    src, pkg = safe_open(a.hf, "pt"), safe_open(a.pkg, "pt")
    bad = 0
    for k in sorted(src.keys()):
        if a.pats and not any(p in k for p in a.pats):
            continue
        w, q = src.get_tensor(k), pkg.get_tensor("model." + k)
        if is_matmul(k):
            d = torch.from_numpy(dequant_q8(q, *w.shape))
            e = ((d - w.float()).norm() / w.float().norm()).item()
            ok = e <= a.max_l2_q8
            print(f"{'ok ' if ok else 'BAD'} {k:62s} Q8 relL2 {e:.4f}", flush=True)
        else:
            ok = q.dtype == torch.bfloat16 and q.shape == w.shape and torch.equal(q, w.to(torch.bfloat16))
            print(f"{'ok ' if ok else 'BAD'} {k:62s} BF16 exact", flush=True)
        bad += not ok
    print("violations:", bad)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
