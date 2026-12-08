# TurboQuant 4-bit KV — handoff (2026-12-08)

Everything needed to resume without re-deriving anything. Branch `tq4-kv`,
HEAD `c9b69276`. Base path (production, no TQ4) is untouched: 298 778 B
xclbin, cos 0.9989 on the unit test.

## Goal

Replace the 16 full-attention layers' bf16 KV cache with a 4-bit TurboQuant
cache (WHT rotation + Lloyd-Max, stored in the rotated domain). Justification:
`attn:gate` is ~99% KV stream (row-bound saved 1.4% while the locks were still
drained), so 1345 ms of the 2679 ms 100k pass is the target; quality is already
gated by the host probe (`FLM_TQ_SIM_BITS=4`, QWEN38_LONG_CONTEXT 4.11).

## Proven and committed

| commit | content |
|---|---|
| `226d9c9e` | `verify/npu/tq4.hpp`: rotated-domain arithmetic; `tools/tq4_test.cpp` gate, worst 3.3e-4 of \|q\|\|k\| vs `tq_sim` |
| `62333a4d` | `kernel/tq4_aie.h`: AIE twin, compiles for aie2p |
| `a1541ff3` | `attn.cc` TQ4 score path behind `-DTQ4_KV` |
| `f521441c` | `verify/npu/tq4_plane.hpp`: 136-byte key rows (128 B indices + f32 rms + pad), 2176 B per 16-key chunk |
| `b2f4afc8` | `attn.cc` reads those rows, rms from the header |
| `20136869` | V path: dequant, per-key RMS weights, one inverse rotation per block; text 13 088 B |
| `7342a613` / `3c8689b7` | CT-side iron (`ATTN_TQ4`), TQ4 bitstream builds and fits: 468 762 B |
| `e3096717` | variant 1 (one merged [K\|V] stream) + recomputed locks; deadlock gone |
| `c9b69276` | `PROJECT_CONTEXT.md` section: kernel complete, MT layout open |

Hardware facts: K chunk 0 and V chunk 0 arrive **byte-exactly** (dump words
`d6c9 995a …` == host `c9 d6 5a 99 …`; rms 0.1611 vs 0.1619, 0.4766 vs
0.4773). A standalone unit (`/tmp/opencode/tq4_block`) runs the same
arithmetic on the NPU at 2.9e-7 vs CPU.

## Open problem

The CT receives exactly **one** 1088-element chunk correctly; every later
chunk is zeros (or, in one variant, an exact repeat of chunk 0), so the
softmax denominator becomes 0 and the output is NaN. Tried, all with the same
outcome:

1. one multi-dim strided BD, `[(16,1088),(4,272),(272,1)]`;
2. one two-plane BD, `[(2,8704),(8,1088),(4,272),(272,1)]`;
3. a 16-BD chain with constant offsets (`offset = k*1088`), no strides at all.

So the dimension-list semantics and the chunk stride are **not** the cause.
The cut after one acquisition points at the CT-S2MM <-> MT sender handshake
(ping/pong arming) or a short shim->MT plane write.

## MT channel map (`attn_memtile_odd`, the only body with the in channel)

- S2MM ch0, `block[1]/[2]`: K into `in_buffer_0/1`, offset 0, len 8704 (TQ4),
  dims `[(128,68),(68,1)]`.
- S2MM ch1, `block[4]/[5]`: V at offset 8704, len 8704.
- MM2S ch0, `block[7]/[8]`: in -> CT, len 17408.
- S2MM ch2, `block[10]/[11]`: o from the CT.
- later blocks: MM2S q to CT, MM2S o to shim.

`attn_memtile_even` is q/o only and numbers its blocks differently — never
patch by block index without reading the body you are in.

## Lock math (paper design)

Per window (128 keys) the producer has 2 plane BDs; the consumer has 16 chunk
BDs:
`2*C = 16` -> producers move `C = 8` credits each; the consumer gives back 16
-> each producer takes `P = 8`; with 2 windows in flight `in_prod init = 32`
(16 for a single-buffer schedule); the chain takes/releases 1 per chunk.

## AIE / DMA gotchas (all paid for)

- A BD whose inner dimension is not a multiple of 8 **bytes** never completes
  (646-byte rows hung, 648 worked).
- The inner dimension is limited in **bytes**: 544 bf16 elements (1088 B) is
  rejected as "size may not exceed 1023"; 272 elements (544 B) works.
- MLIR `dimensions` are highest-first; the lowering reverses them; the 4th
  (highest) is the **repeat** and is not part of `len`; `len` = product of the
  three lower dimensions (`AIEDMATasksToNPU.cpp`).
- At most **48 BD IDs per tile** (`AIEAssignBufferDescriptorIDs.cpp`); a 32-BD
  chain plus the rest overflows.
- An `external_func` argument type must be the exact memref the CT buffers use.
- The kernel Makefile does not track `-D` flags: `rm -rf build` after changing
  `KERNEL_ARGS`.
- AIE C++ has no `sqrtf` and no calls: everything inlined; Peano does not zero
  `.bss`, so statics need an initialiser.
- CT data budget: the base uses ~56 KiB of 64; the 8 KiB dequant scratch fits
  only after the in buffers shrink to 2176 B (that is why the packed layout and
  the scratch were one change; without it the link is 132 B over).

## Build / run

```sh
export MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie
export PATH=/tmp/opencode/xrt/root/usr/bin:$PATH        # xclbinutil
cd ~/projects/NPU2/FastFlowLM/flm-dev-kit && source FLM_Xclbin/setup.sh
export PATH=/tmp/opencode/xrt/root/usr/bin:$PATH

cd FLM_Xclbin/Qwen3_8/gated_attention_prefill
rm -rf build
ATTN_TQ4=1 make bitstream MODEL_TYPE=QWEN3_8_27B \
  KERNEL_ARGS="-DMODEL_TYPE=QWEN3_8_27B -DTQ4_KV"
ln -sfn QWEN3_8_27B/xclbins build/xclbins

# host (TQ4)
g++ -std=c++20 -O2 -fopenmp -mavx2 -march=native -mfma -DTQ4_KV \
  -Ihost -I../../host_common -I<FLM_DLL/detail/qwen3_8mtp_npu> -I<FLM_DLL/include> \
  -I/opt/xilinx/xrt/include host/host.cpp host/cpu_ref_attention.cpp \
  -L/opt/xilinx/xrt/lib -lxrt_coreutil <repo>/src/lib/xrt/libaiebu.a \
  -lboost_program_options -lboost_filesystem -o run_tq4.exe

LD_LIBRARY_PATH=/opt/xilinx/xrt/lib:/tmp/opencode/xrt/root/usr/lib:... \
  ./run_tq4.exe -l 128 -b 0
```

## Next experiments (in order)

1. **Dump the MT sender's chunk 1.** Re-add the dump: capture `k_was` into
   `static bf16 dump_buf` at `block_idx==0 && j==1`, hand it to `o` (as in the
   earlier dump), print words `1088..1103` on the host. If the bytes are
   there, the CT's second acquisition is not armed; if not, the shim->MT plane
   write is short.
2. Read `lib/Dialect/AIE/Transforms/AIEObjectFifoStatefulTransform.cpp` and
   `programming_examples/basic/passthrough_dmas/` — the canonical producer
   arms BD -> waits lock -> consumer releases pattern — and diff against the
   MT body.
3. If the handshake is the issue, consider the object-FIFO form for the in
   path (the tool generates the locks/BDs), or a single-plane, single-buffer
   schedule with explicit `use_lock` values copied from `passthrough_dmas`.
4. Only after the stream is right: V-path A/B vs `cpu_ref`, then 17k/100k.

## Artifacts outside the repo

- `/tmp/opencode/tq4_block`: the standalone dequant unit (2.9e-7 on NPU).
- `/tmp/opencode/tq_kernel/NOTES.md`: the running log, duplicates much of this.
- `/tmp/opencode/dispatch_proto`: the two-kernels-in-one-CT prototype (M=8
  project, shelved: 77.8 KiB of buffers vs 64 KiB per CT).

## Continuation prompt (paste into a fresh session)

```
You are resuming TurboQuant 4-bit KV work in /home/opencode/projects/NPU2/FastFlowLM
on branch tq4-kv (HEAD c9b69276). Read TQ4_HANDOFF.md at the repo root first;
it is the single source of truth (status, MT channel map, lock math, AIE
gotchas, build commands, next experiments). Also read PROJECT_CONTEXT.md
section "TurboQuant 4-bit KV: kernel complete, MT layout open".

State: the TQ4 attention bitstream builds (468 762 B) and runs on the NPU
(RyzenAI-npu6, aie2p). The dequant arithmetic is proven on hardware (2.9e-7 in
the standalone unit) and the first K/V chunks arrive byte-exactly in the real
attention unit, but every chunk after the first is zero, so the softmax
denominator hits 0 and the output is NaN. Strided BDs, two-plane BDs and a
16-BD chain with constant offsets all fail the same way, so the dimension-list
semantics is not the cause; the prime suspect is the CT-S2MM <-> MT ping/pong
arming handshake.

Do exactly the next experiment from the handoff: capture the second chunk
(j==1) into a static dump buffer inside attn.cc, hand it to `o`, print words
1088..1103 on the host, and compare with the expected key-16 row. Report
whether the bytes are present in the MT or not, then choose the follow-up from
the handoff. Do not change the base (non-TQ4) path; a clean build is required
after any KERNEL_ARGS change. Do not guess BD shapes: three were already
eliminated. Answer the user in Russian; keep reports short and numeric.
```
