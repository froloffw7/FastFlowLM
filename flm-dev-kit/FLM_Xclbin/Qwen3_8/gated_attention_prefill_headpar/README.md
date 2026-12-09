<!-- Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved. -->

# Head-parallel prefill core — bit-exact with lq=8

`attention_prefill_headpar.xclbin` is a second verify-attention bitstream for
the same 8-row batch as `gated_attention_prefill_lq8`. It does **not** split the
keys: it splits the **24 q heads** across the 24 computing CTs, and each CT runs
the lq=8 block loop verbatim for exactly one head over the whole context.

The point is arithmetic, not only speed. Every head's `o` is the single-walk
bf16 computation the drafter was calibrated against, so there is no partial
softmax and no host combine. The standalone driver proves it: on synthetic
q/K/V it runs this bitstream and the production lq=8 bitstream on the same
buffers and compares every bf16 of `o` — 0 mismatches at `L_begin` 0, 7, 63,
127, 128, 129, 500, 1000, 2048, 4096, 8192 and 17000, and at `L` 1, 5, 7, 8.

## Floorplan

Six compute columns (0,1,2,4,5,6) x four CT rows; columns 3 and 7 are q hubs
(their CTs are idle). Heads are contiguous four-head chunks so every sub-pass
uses all four rows where possible:

    c0 [0-3]   kv0            c3 [12-15] kv2
    c1 [4,5]   kv0            c4 [16,17] kv2
       [6,7]   kv1               [18,19] kv3
    c2 [8-11]  kv1            c5 [20-23] kv3

`c1` and `c4` run two sub-passes (one KV head each); their rows 2 and 3 drain
the broadcast and write no `o`. Eight sub-passes total: critical path 2L key
walks per CT against lq=8's 6L, aggregate K/V traffic 8L against 12L.

* **q** — the half's hub memtile (MT3 for 0-2, MT7 for 4-6) receives one 16 KiB
  block per (column, sub-pass) from DDR: four heads x eight rows. It fans each
  block out to the four CTs of its column on its own MM2S channel; the CT reads
  its head slot at `row * 8 * 256` and finds it in the dim-tile layout the
  kernel expects (the hub relay applies the same permutation lq=8's q
  broadcast does).
* **K/V** — each compute column has its own shim and memtile; the shim streams
  the column's KV head in 128-key blocks and the memtile broadcasts K+V to the
  four CTs with the lq=8 dim-tile layout.
* **o** — no combine. Each CT writes its head's 8x256 bf16 into the column
  memtile, which sends the assembled 4 (or 2) heads to the shim; the shim
  scatters them to `[token][head][dim]`.

Engine wiring: `FLM_Q38_HEADPAR=1` builds `prefill_attn_op_headpar` and
`prefill_attn_block` selects it for `L <= 8`. Default off; lq=8, lq=16 and the
production paths are untouched.

## Measured

17k, `FLM_Q38_FORCE_HYBRID_ATTN=1`, same prompt:

| core | verify attn core | verify pass | decode t/s | DFlash acceptance | answer |
|---|---|---|---|---|---|
| lq=8 | 18.5-20.5 ms/layer | 1622 ms | 2.20 | 3.38 | baseline |
| headpar | **10.0-10.4 ms/layer** | **1477 ms** | **2.43** | **3.38** | byte-identical |

At 2k the same: acceptance 2.33, identical answer, 2.99 t/s.

100k A/B (98381-token prompt, `cr100_a` cold then `cr100_b` warm, fresh
server per core):

| phase | lq=8 | headpar |
|---|---|---|
| verify core, warm | 61.5-62.0 ms/layer | **24.8-27.0 ms/layer** (2.45x) |
| warm decode | 2.539 t/s | **3.333 t/s** (+31%) |
| acceptance, cold / warm | 2.85 / 3.60 | 2.85 / 3.60 |
| answer, cold / warm | baseline | byte-identical |

## RTP addresses (per build)

`attn.mlir.prj/input_with_addresses.mlir`: `L_begin=57600`, `L_chunks=11392`,
`window_size=43136`, `L_valid=57632`.

## BD layout notes

* The CT `q` buffer is dim-tile major (`q[(d/8)*64 + row*8 + d%8]` per head
  slot); a row-major relay still gives ~0.9997 cosine but is not bit-exact.
* A shim BD id is shared by both directions; use disjoint ranges: K 0/1,
  V 2/3, o 4/5 on a compute shim, q 0..3 on a hub shim.
* Post every o descriptor before the first wait, and wait once per
  (column, sub-pass); the last o also implies that column's K/V and q were
  consumed.
* The hub memtile's inbound chain order is (member column, sub-pass); the
  sequence posts q in exactly that order.
* RTPs must be read after the q acquire; the cores loop, so a read before the
  lock sees the previous dispatch's words.

## Build / run

```sh
export MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie \
       PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie
source flm-dev-kit/FLM_Xclbin/setup.sh
make MODEL_TYPE=headpar bitstream
make MODEL_TYPE=headpar host CXX=g++
./run.exe 505 8          # L_begin L_valid
```

The driver also needs the production lq=8 xclbin for the bit-exact gate
(`HEADPAR_LQ8_XCLBIN`, default
`/tmp/opencode/flm_d1/xclbins/Qwen3.8-27B-NPU2/attention_prefill_lq8.xclbin`);
without it, it runs this bitstream alone against the CPU reference.
