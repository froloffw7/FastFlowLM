# TurboQuant 4-bit KV — handoff (2026-12-08, updated 2026-12-09)

**Status: DONE.** TQ4 prefill passes: cos 0.998496 (base 0.998953), 70.3 ms.
Root cause (blocked `y` layout) and fix are in "Session 3" at the end.
Branch `tq4-kv`, HEAD `17aa1b11`, all changes uncommitted.

Everything needed to resume without re-deriving anything. Base path
(production, no TQ4) is untouched: cos 0.998953 on the unit test.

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

Resolved on 2026-12-09 (session 3). The bug was not in the relay or the math:
`y`/`o` is stored 8x8-blocked, and the inverse WHT was applied per contiguous
256-float "row". `from_domain_rows` is now layout-aware; TQ4 passes
(cos 0.998496) with the IRON byte-identical to base. See "Session 3".

The historical lock/relay investigation and its fixes remain in "Session 2".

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

## Status: DONE (2026-12-09, session 3)

The TQ4 attention prefill path now works:

```
base (bf16)  cos 0.998953,  3.4 ms
TQ4 (4-bit)  cos 0.998496, 70.3 ms   PASSED
per-head cos >= 0.9984 (all 24 heads), cross-head control 0.024
```

Root cause and fix are in "Session 3" below. Diagnostics are removed from the
tree; `input_with_addresses.mlir` is byte-identical to the saved base copy
(`/tmp/opencode/base_addr.mlir`), so the IRON path is exactly the base one and
the non-TQ4 path is untouched.

Build/run commands are unchanged from the Session 2 section:

```
export MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie
cd $HOME/projects/NPU2/FastFlowLM/flm-dev-kit && source FLM_Xclbin/setup.sh
cd FLM_Xclbin/Qwen3_8/gated_attention_prefill
rm -rf build
ATTN_TQ4=1 make bitstream MODEL_TYPE=QWEN3_8_27B \
  KERNEL_ARGS="-DMODEL_TYPE=QWEN3_8_27B -DTQ4_KV"
ln -sfn QWEN3_8_27B/xclbins build/xclbins
g++ -std=c++20 -O2 -fopenmp -mavx2 -march=native -mfma -DTQ4_KV \
  -Ihost -I../../host_common \
  -I$HOME/projects/NPU2/FastFlowLM/flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu \
  -I$HOME/projects/NPU2/FastFlowLM/flm-dev-kit/FLM_DLL/include \
  -I/opt/xilinx/xrt/include host/host.cpp host/cpu_ref_attention.cpp \
  -L/opt/xilinx/xrt/lib -lxrt_coreutil \
  $HOME/projects/NPU2/FastFlowLM/src/lib/xrt/libaiebu.a \
  -lboost_program_options -lboost_filesystem -o run_tq4.exe
LD_LIBRARY_PATH=/opt/xilinx/xrt/lib/x86_64-linux-gnu:/tmp/opencode/xrt/root/usr/lib/x86_64-linux-gnu:/opt/xilinx/xrt/lib:/tmp/opencode/xrt/root/usr/lib \
  ./run_tq4.exe -l 128 -b 0
```

---

## Session 2 (2026-12-09): MT relay restored, base-shaped plane, exact isolation

### State

- Branch `tq4-kv`, HEAD `17aa1b11`. 7 modified files (uncommitted):
  `tq4_plane.hpp`, `host.cpp`, `seq_gen.hpp`, `attn_aie.py`, `attn_tile.py`, `attn.cc`, `tq4_aie.h`.
- Base (non-TQ4) path untouched and passing: **cos 0.998953, NPU 3.4 ms**.
- TQ4 builds and runs: **NPU ~70 ms, cos 0.012** (FAILED, but no hang).

### What now works (proven with dumps)

- MT relay restored (`shim IT3/IT7 -> MT3/MT7 -> CT`); shim cannot broadcast to
  16 CTs directly (bypass delivers nothing).
- The only memtile S2MM shape that delivers is the **base bf16-shaped 64-KB
  plane (512 B per key)**. All 160/256-B planes delivered only one innermost
  element, invariant to shim BD shape/burst/D0/MT dims.
- Key stored as one 16-bit slot per dim: `[12-bit rms][4-bit code]`; the kernel
  dequantises **element-wise in place** (`cb[code]*rms` at the same address),
  so `_attn_qk`/`_attn_fv` see the base layout unchanged. `from_domain` runs
  once per block (`from_domain_rows`).
- Verified against the host: rotated V dims 0..15 match (`v_rot` vs `y`), and
  the K scores for **keys 0..7 of chunk 0 match `q0.k[k].scale` exactly**.

### Causes found and fixed this session

1. RTP addresses move when the CT buffer layout changes; the host hardcodes the
   base's. Fixed by making the IRON exactly the base (removed the scratch
   buffer) so RTP is again 61568/11904/61600/11936.
2. 16 inlined `tq4aie::from_domain` calls made the kernel time out at 60 s;
   a single `from_domain_rows(y, lq, dh, seed)` runs in ~70 ms.
3. rms range was [0.05,0.30] but V rms is ~0.5 (saturated); widened to
   [0.02,0.78] in both `tq4_plane.hpp` and the kernel.

### Remaining defect (exactly isolated)

In chunk 0, token 0, the scores are:
```
s_ref : 0.0017 0.0438 0.0302 -0.0094 0.1045 0.0141 0.0059 -0.0141 | 0.0001 0.0064 -0.0262 ...
s_pre : 0.0015 0.0435 0.0295 -0.0099 0.1035 0.0138 0.0056 -0.0142 | 4.78   1.77  -1.26  ...
```
Keys 0..7 match; **keys 8..15 are wrong** (different values, not a scale).
So the second 8-key tile (`_attn_qk`'s `pK2 = pK + MMUL::size_B`, buffer
positions 64..127 + colA*128) holds the wrong data. This spreads the softmax,
so `y` accumulates the wrong keys and the output decorrelates (cos ~0).

Note: the dequant itself is element-wise and correct; the problem is which
(key, dim) the base S2MM's swizzle puts at those positions in the CT in-buffer
for the **second key tile**, or the host's packing for keys 8..15.

### Next experiments (in order)

1. Dump the dequantised K at the second-tile positions (`inbuf[64..127]` and
   `+colA*128`) and compare with the host's slot decode; this shows whether the
   tile is shifted or the values differ.
2. Build the base with the host storing the reconstructed `k_host`/`v_host`
   (already computed in `pack_plane`) and dump the same positions; if the base's
   second tile also differs, the host packing for keys 8..15 is wrong.
3. If the tile is shifted, derive the exact S2MM swizzle (base dims
   `[(8,4096),(16,8),(32,128),(8,1)]`, len 32768) and either pre-permute the
   host plane accordingly or adapt the dequant's position mapping.


---

## Session 3 (2026-12-09): root cause found, TQ4 passes

### Two measurement mistakes that hid the bug

1. **The `o` DMA scatters an 8-row x 8-dim CT block** to
   `o_npu[token*DQ + dim]` (`o_dims = [(lq//8, 8*d), (d//8, 8), (8, d), (8,1)]`).
   Writing `o[0..63] = dump_k2[0..63]` therefore put `dump_k2[0..7]` at
   `o_npu[0..7]` but `dump_k2[8..15]` at `o_npu[256..263]`.  Earlier prints of
   `o_npu[8..15]` were the real y output of token 0 dims 8..15, not K/V
   elements.  Consequence: the "keys 8..15 are wrong" conclusion was an
   artifact; a correct dump showed **all 16 scores match q0.k[k].scale**.
2. **The `in` buffers are refilled by DMA after `_lock_release(in_prod_lock)`**,
   so a K dump positioned after the mmul can read the next ping/pong transfer
   (the compiler is free to sink the loads).  V must be captured inside the
   dequant loop, under the lock.

### The actual bug

`y` (and the `o` block) is **not** `[row][dim]`.  `scale_div_aie` loads 64
contiguous floats as eight rows x eight dimensions and broadcasts `l[0..7]`,
so the layout is

```
y[block(o_row)][dim_block][row][dim_in_block]
y index = (r/8)*8*dh + (d/8)*64 + (r%8)*8 + (d%8)
```

Equivalent: `y[o_col*64 + r*8 + c]` is row `r`, dimension `o_col*8 + c`.
`from_domain_rows` applied a plain contiguous 256-float inverse WHT at
`y + r*256`, i.e. it mixed eight different query rows per transform.  Direct
proof: `y` before the call equalled `H(v0)` in dims 0..7, while dims 8..15
belonged to another row; after the call the vector was unrelated to `v0`.

Everything else was already correct: K dequant, V dequant (captured under the
lock: cos 1.0000 vs `H(v_host)`, keys 0 and 8), scores (16/16 exact), causal
mask (`s_post = [s0, -inf, ...]`), softmax (`[1, 0, ...]`).

### Fix (kernel/tq4_aie.h)

`from_domain_rows` is now layout-aware:

- len 1/2/4 butterflies stay inside one 8-dim block (contiguous 8 floats);
- len 8..128 butterflies pair dimension blocks, which are 64 floats apart;
- the 1/sqrt(n) scale and the LCG sign pattern are applied in natural
  dimension order through `base[(d>>3)*64 + (d&7)]`.

`from_domain` is kept as a non-inlined standalone reference; the noinline
change was tried while chasing the bug and is harmless (it was not the cause).

### Result

`./run_tq4.exe -l 128 -b 0`: cos 0.998496, normalized MSE 0.0029, NPU 70.3 ms,
all 24 heads >= 0.9984, control 0.0242, PASSED.  Base remains cos 0.998953.
The IRON output is byte-identical to the base one, and every kernel change is
inside `#if defined(TQ4_KV)`.

### Speed (same session): 70.3 ms -> 8.7 ms

The scalar slot dequant (per-element byte loads, table index, float FMA) was
the entire TQ4 overhead.  It is now `tq4aie::dequant_slots()`:

- 32 slots per iteration (one 512-bit load), code = `slot & 0xF`,
  rms_q = `slot >> 4`;
- the codebook entry comes from a 15-`aie::select` tree over the four code
  bits, the rms from `aie::to_float(rms_q) * step + 0.02`, and the product is
  rounded to bf16 once (same arithmetic as before);
- the function is `__attribute__((noinline))`: inlined into `attn` it spilled
  ~2 KB of vectors and the frame reached 4160 B against the core's 3072 B
  stack, which hung the kernel.  Out of line the frames are 1984 B (`attn`)
  + 640 B (`dequant_slots`), which fits.

Measured on `./run_tq4.exe -l 128 -b 0`:

| kernel | NPU | cos |
|---|---|---|
| base bf16 | 3.4 ms | 0.998953 |
| TQ4, scalar dequant | 70.3 ms | 0.998496 |
| TQ4, 16-lane vector dequant | 9.83 ms | 0.998517 |
| TQ4, 32-lane vector dequant | **8.73 ms** | **0.998517** |

The inverse WHT is layout-aware and runs once per chunk; the remaining gap to
the base is the dequant of 524k slots per CT.  A further step would be the
LUT16 hardware (`aie::lut` + `aie::parallel_lookup`), but the required table
layout for a 16-entry LUT (4 banks) is not documented in the installed headers
and was left out.

### Important correction: the TQ4 IRON bypass was still in the tree

The successful Session-2/3 runs were built **incrementally** on top of an MLIR
generated earlier, which had the shim -> memtile -> CT relay.  `attn_aie.py`
still carried the `if TQ4:` bypass branch (shim -> CT directly, one BD per CT
arm); a clean `rm -rf build` therefore regenerated a bypassing dataflow and the
kernel hung (all-zero output, 60 s timeout).  The bypass cannot work: the shim
has one connection and cannot broadcast one in-stream to the four CTs.

Fixed by deleting the TQ4 branch: both bf16 and TQ4 now use
`IT -> MT -> CT` (`connect_dma(IT[4*j+3], MT[4*j+3], 0, 0)` etc.).  With that,
a clean build produces an `input_with_addresses.mlir` byte-identical to the
saved base one, and the run passes (cos 0.998517, 8.5-9.5 ms over two runs).

Always build with `rm -rf build` after touching IRON: an incremental build can
silently keep a stale dataflow that no longer matches the sources.

---

## Session 4 (2026-12-09): TQ4 inside `flm` (prefill-only package)

A portable HRX tree with the TQ4 prefill core was built and run on the real
Qwen3.8-27B model.  Engine integration (all gated by `FLM_TQ4`, off by default):

- `verify/npu/attn_layer.hpp`: `append_rows()` packs each K/V head into slots
  when the prefill module is writing; `to_packed()` / `to_bf16()` switch the 16
  attention caches between slots and bf16 at phase changes; `set_tq4_write()`.
- `prefill/npu/prefill_attn_op.hpp`: q is rotated per head (`to_domain`,
  seed 0x1234) before the dispatch, matching the kernel's inverse transform.
- `common/layer_stack.hpp`: the three helpers over the 16 layers.
- `qwen3_8mtp_npu.cpp`: prefill packs + writes packed; `_verify_window` unpacks
  before the bf16 verify/decode kernel; `speculate()` refuses to run (the MTP
  draft cores read bf16 K/V).

Run recipe (one instance at a time -- the model is 17 GB, two instances OOM):

```
# 1) TQ4 xclbin (423706 B)
cd flm-dev-kit/FLM_Xclbin/Qwen3_8/gated_attention_prefill
ATTN_TQ4=1 make bitstream MODEL_TYPE=QWEN3_8_27B \
  KERNEL_ARGS="-DMODEL_TYPE=QWEN3_8_27B -DTQ4_KV"

# 2) HRX engine libs
cd flm-dev-kit/FLM_DLL && FLM_USE_HRX=1 bash build.sh

# 3) portable tree
cmake --install ../src/build --prefix /tmp/opencode/flm_tq
cd /tmp/opencode/flm_tq
mv flm flm-real; cp flm-wrapper.sh flm; chmod +x flm
cp <attn.xclbin> xclbins/Qwen3.8-27B-NPU2/attention_prefill.xclbin
cp <FLM_DLL/build/lib/libqwen3_8mtp_npu.so> lib/
# wrapper: export FLM_TQ4=1 and FLM_DISABLE_SPECULATION=1

FLM_MODEL_PATH=/home/opencode/models ./flm serve qwen3.8-mtp:27b -p 52630
```

Results (greedy, temperature 0, `FLM_DISABLE_SPECULATION=1`):

| prompt | TQ4 | stock |
|---|---|---|
| capital of France | Paris | Paris |
| 2+2 | 4 | 4 |
| 17*23 | 391 (lp 0.0 on every digit) | 391 (lp 0.0) |
| secret word BANANA | BANANA | BANANA |
| four-line autumn poem | coherent | coherent |

Prefill TTFT ~3.6-4.0 s (same as stock), decode ~0.6-0.9 s/token (bf16 verify
after the repack).

**RMS range bug (found while chasing 17*23 = 390).** The real model's per-head
K/V rms is K ~1.1-1.6 and V 0.28-5.8, but the slot field only covered
[0.02, 0.78]: every K vector and most large V vectors saturated, scaling the
cache down (V by up to 6x).  That was the whole quality loss: with
[0, 16] (step 16/4095, relative error <= 0.4% at rms 0.5) the model answers
17*23 = 391 with logprob 0.0, recalls BANANA, and writes coherent text.  The
synthetic verify unit still passes (cos 0.998521).  `FLM_TQ4_LOG=1` prints the
first row's rms per attention layer.

Decisive control (same TQ4 xclbin, packing switched off with `FLM_TQ4=0`, so the
kernel reads bf16 as slots):

| run | "The secret word is BANANA..." |
|---|---|
| TQ4 xclbin, FLM_TQ4=0 | "I cannot provide the secret word." |
| TQ4 xclbin, FLM_TQ4=1 | BANANA |
| stock bf16 xclbin | BANANA |

So the packing + q rotation are what make the TQ4 core work, and the quality on
a context-recall task matches stock.

**Environment note:** running the TQ tree and the stock tree at the same time
(2 x 17 GB) got both OOM-killed; the `amdxdna` node disappeared and came back
after a few minutes.  Run one `flm` instance at a time and kill it before the
next start.

### Verify/decode TQ4 port: implemented, opt-in, quality regression

`gated_attention_verify` now has a TQ4 build (`-DTQ4_KV`, kernel changes only;
the IRON and the RTP addresses 57344/36864 are unchanged):

- `kernels/rope.cc`: packs the new K/V rows into slots (float scratch, one
  rounding) and rotates each real q head into the stored domain.
- `kernels/attn_qk.cc`: dequantises the K chunk in place.
- `kernels/attn_kv.cc`: dequantises the V chunk and applies the blocked inverse
  WHT to `y` (8 q-head rows, same 8x8 layout as the prefill).
- Engine: `FLM_TQ4_VERIFY=1` keeps the cache packed and skips the repack;
  without it the prefill-only path still runs (base verify xclbin + repack).

Result with the full TQ4 decode path (`FLM_TQ4_VERIFY=1`): coherent, Paris
correct, but **17*23 = 390** (stock/prefill-only 391) and BANANA -> BANANAS.
A float q rotation did not change it, so the cause is not WHT precision: it is
the 4-bit cache in decode itself (the prefill-only path decodes from bf16
reconstructions and keeps 391).  Fixing it needs a better decode quantiser
(codebook fitted to the real rotated distribution, more bits for V, or mixed
bit-widths), not more rotation precision.  MTP_decoding would inherit the same
regression, so its port is intentionally left until that is solved.

The portable tree at `/tmp/opencode/flm_tq` is restored to the validated
prefill-only configuration (base attention_layer.xclbin; 7/7 A/B).

### 5-bit code attempt: register-limited, reverted

Tried `[11-bit rms][5-bit code]` with a 32-level Lloyd-Max table (generated
here), updating the host packer, both kernel headers and the engine.  The
prefill kernel then **hangs deterministically** (60 s timeout) with both a
5-level select tree and two independent 4-level trees: 32 broadcast leaves do
not fit the AIE vector register file, and Peano's spills/miscompile wedge the
core (the 4-bit 15-select version compiles to a 2.3 KB frame and runs).

Reverted to the committed 4-bit `[12-bit rms][4-bit code]` state:
unit test cos 0.998521, 8.0 ms; model 17*23 = 391, BANANA.  Tree restored to
the validated prefill-only package.

The way to get more code bits is to drop the select tree: the intended fast
path is the AIE2 LUT16 hardware (`aie::lut` + `aie::parallel_lookup`), which
does the 16/32-entry lookup in one instruction and frees the registers.  That
is also the prerequisite for a V-only 5-bit format and for the MTP port.

### 5-bit code, second attempt: fits the registers, not the model

Two noinline 16-entry select trees (low/high CB5 + bit-4 select) avoid the
32-leaf register blow-up: prefill unit test cos **0.998598**, 11 ms, frame
2560 B.  The verify qk/kv tiles needed a 2 KB stack (1 KB overflowed and the
first decode timed out).  The full path then runs but produces truncated
outputs (17*23 -> "3", BANANA -> "BAN", Paris correct): the 5-bit decode is
still not acceptable.  Reverted to the 4-bit prefill-only package (17*23 =
391, BANANA, 7/7 A/B), which is the validated configuration.

The next step remains the LUT16 hardware (or a decode-specific quantiser);
only then are a V-only 5-bit format and the MTP_decoding port worth doing.

---

## Session 5 (2026-12-10): LUT16 works; prefill dequant via `aie::parallel_lookup`

The 16-entry LUT is now the prefill dequant path.  The key was the address
semantics, which the docs do not pin down for a table this small, so it was
probed on npu2 with a one-core unit (`iron/lutprobe_aie.py`, since removed):
the table was a ramp (entry i = bf16(1 + i/128)) and the host read back the
entry each key selected.  With the `[v0..v15][v0..v15]` layout:

| `step_bits` | key -> entry |
|---|---|
| 0 | `key` (0..15), `key-16` for 16..31 (the duplicated run) |
| 1 | `key >> 1` |
| 2 | `key >> 2` |

So `step_bits=0` is the correct one for a 16-entry bf16 table.  The earlier
`step_bits=1` attempts (cos 0.05..0.26) were reading `code>>1`; the MXFP4
`step_bits=0` mapping was right but both `.data` arrays sat in one bank.

**Bank placement.**  `aie::parallel_lookup` reads `ab` and `cd` in the same
cycle, so they must be in different banks.  This toolchain's linker does not
support the `.aie.bank0/1` sections (`ld.lld: ... is being placed in
'.aie.bank0'`), and `__aie_dm_resource` on `.data` pointers does not move the
arrays: both land in the one `data` region (bank 3) and the lookup returns
garbage.  The fix is two IRON buffers with `mem_bank` 0 and 3
(`iron/attn_tile.py`).  `initial_value` was deliberately not used: the kernel
fills both 64-byte tables from `CB4_BITS` at `attn()` entry (`init_lut`), so
the tables are ordinary buffers and the CDO has no table payload.

**RTP shift.**  The allocator places the two 64-byte buffers at the start of
banks 0 and 3 (0xC00 and 0xC000), so every buffer in those banks shifts by 64
bytes.  The TQ4 build's RTP addresses are now
`L_begin=61632, L_chunks=11968, window_size=61664, L_valid=12000`; the engine
selects them when `FLM_TQ4=1` (`common/layer_stack.hpp`) and the unit host's
`seq_gen.hpp` defaults are gated on `TQ4_KV`.  The non-TQ4 build is unchanged
(the buffers and the signature are gated by `ATTN_TQ4` / `TQ4_KV`).

Results:

```
prefill unit (TQ4, 128 tokens)  cos 0.998521  8.1 ms  PASSED
model (FLM_TQ4=1, no speculation)
  17*23                         391
  capital of France             Paris
  secret word                   BANANA
  autumn poem                   coherent
```

The LUT does not change the unit time much (the select tree was already
8.0 ms); its value is the register headroom (the 32-slot fetch no longer
builds 16 broadcast leaves), which is the prerequisite for a V-only 5-bit
format and the MTP port.  Package `/tmp/opencode/flm_tq` updated with the
rebuilt HRX engine and `attention_prefill.xclbin`.

---

## Session 6 (2026-12-10): V-only 5-bit (K 4-bit, V 5-bit)

The 32-entry LUT probe (same one-core design, ramp table) showed that a
32-entry table needs **one pair** of buffers: keys 0..31 return entries
0..31 with `step_bits=0`, layout `[v0..v15][v0..v15][v16..v31][v16..v31]`.
No bit-4 select tree is needed.

Format now:

| plane | slot |
|---|---|
| K | `[12-bit rms][4-bit code]`, CB4, step 16/4095 |
| V | `[11-bit rms][5-bit code]`, CB5 (32-level Lloyd-Max), step 16/2047 |

The CB5 table was generated by the same Lloyd-Max iteration as CB4 and
cross-checked against the repo's 16-level table (max centroid difference
5e-4).  The prefill kernel keeps the K LUT and adds `init_lut5` /
`dequant_slots_v`; IRON now allocates four buffers (K 64 B pair, V 128 B
pair) in banks 0/3, so the TQ4 RTP addresses are
`L_begin=61760, L_chunks=12096, window_size=61792, L_valid=12128`.
The engine and the unit host were updated together.

`FLM_TQ4_VERIFY` is now a no-op (`verify_tq4()` returns false): the verify
kernels still decode 4-bit slots, so the packed cache is always repacked to
bf16 before a verify dispatch.  The base bf16 verify is the validated path;
the TQ4 verify kernels would need a 5-bit V dequant before they can be
re-enabled.

Results:

```
prefill unit (TQ4, 128 tokens)  cos 0.998636  8.1 ms  PASSED
model (FLM_TQ4=1, no speculation)
  17*23                         391
  capital of France             Paris
  secret word                   BANANA
  autumn poem                   coherent
```

The V 5-bit reconstruction is slightly better than 4-bit (unit cos
0.998636 vs 0.998521) at the same prefill time.  It is the format the
MTP/draft port needs: the draft cores can read the same 4-bit K and 5-bit
V slots with the two LUT pairs instead of a separate bf16 cache.

---

## Session 7 (2026-12-10): TQ4 verify quality restored; MTP enabled

The verify kernels got the same LUT treatment as prefill: K uses the
16-entry table, V the 32-entry one, with two `mem_bank` 0/3 buffers per
tile.  The TQ4 verify build moves only the qk RTP (57344 -> 57408); kv
stays 36864, and `layer_stack` selects 57408 only when
`FLM_TQ4_VERIFY=1`, so the base verify xclbin keeps its 57344.

**Root cause of the 390/BANANAS decode regression.**  The device packer
`tq4_aie.h::pack_row_f32` (used by `rope.cc` for the new decode rows)
normalised neither K nor V before `to_domain`: the codebook is N(0,1) but
the WHT input had the row's rms scale, so the stored codes were the wrong
levels and every new decode row was scaled by ~rms.  The engine's host
packer had always normalised, so the prefill cache and the decode rows
disagreed.  Fixing both packers (K 4-bit and the new V 5-bit) restored
the verify path:

```
FLM_TQ4=1 FLM_TQ4_VERIFY=1
  17*23                         391
  capital of France             Paris
  secret word                   BANANA
  autumn poem / 64-item list    coherent / correct
```

**MTP.**  `speculate()` now allows `FLM_TQ4=1` when `FLM_TQ4_VERIFY=1`
(the verify core reads packed slots; the draft keeps its own bf16 cache).
128-token generation, greedy:

| run | decode | tps | acceptance |
|---|---|---|---|
| speculation ON | 22.7 s | 5.64 | 6.06, hit 89.3% |
| speculation OFF | 134.9 s | 0.95 | - |

5.9x decode speedup with the same 215-character output.  The package
wrapper now exports `FLM_TQ4=1`, `FLM_TQ4_VERIFY=1`,
`FLM_DISABLE_SPECULATION=0`.

The verify IRON gates the LUT buffers on `TQ4_KV=1`, which the Makefile
derives from `KERNEL_ARGS`; the base build keeps the old kernel signature
and its qk RTP at 57344 (rebuilt: 413354 B, RTP 57344/36864).  The TQ4
verify build is 449242 B, RTP 57408/36864.

## Session 8 (2026-12-11): speed -- where TQ4 loses, and the bf16-prefill hybrid

### What the format actually is

A TQ4 slot is 16 bits per dimension (`[12-bit rms][4-bit code]` for K,
`[11-bit rms][5-bit code]` for V), chosen because the memtile S2MM only
delivers the base bf16 plane shape (128 keys x 256 bf16).  **The TQ4 cache
is therefore the same size as bf16 -- it saves no memory**; its only cost
is the per-tile dequant.  Real 4-bit packing needs the DMA plane geometry
changed, not just the codebook.

### Profile (exact croft request, 8426 prompt, `FLM_SPEC_PROFILE=1`)

| stage | bf16 | TQ4 |
|---|---|---|
| prefill `attn:gate` | 4.68 s (dev 3.66) | 44.05 s (dev 40.74) |
| prefill `attn:append_rows` | 3.69 s | 11.63 s (host 8.90) |
| prefill total | 88.1 s / 95.6 tps | 136.5 s / 61.7 tps |
| verify | 124.7 ms/row | 235.7 ms/row |

The gate delta is the dequant running inside every CT on every KV tile --
O(L^2) work per layer.  `Draft` is 0.0 ms in the profile because the NPU
queue serialises it behind verify; the cycle total is what matters.

### MTP head vs long-context lookup

With `-c 32768` the engine prints `context 36864 exceeds the MTP head's
16384-row layout cap -- MTP head off, long-context lookup drafter enabled`.
Every earlier "MTP" number at 32k was the **lookup** drafter (acceptance
6.5), not the learned head.  To exercise the real MTP head use `-c 12288`
(capacity 16384); the exact 8426+1542 prompt fits.  The 0.14 reference log
ran at capacity 16000, i.e. also the real head.

### Hybrid: bf16 prefill attention, TQ4 verify

`FLM_TQ4_PREFILL_BF16=1` runs the **base** attention_prefill.xclbin while
append_rows writes bf16 rows, then packs the whole cache once, lazily,
before the first verify (`prefill_verify` / `_verify_window` ->
`to_packed_attn_caches`).  The pack is OpenMP over rows (~1 s at 8.4k).

Two host paths had to be gated on `!prefill_bf16()` or the base core gets
TQ4 parameters: the prefill RTP bank shift (`layer_stack`) and the q
rotation into the codebook domain (`prefill_attn_op`).  With those gated,
the hybrid prefill hidden states are bit-identical to bf16 (verified by a
checksum), so the DFlash2 taps are exact too.

Prefix-cache snapshots (`read_rows`/`write_rows`) now always store packed
rows: `read_rows` packs first, `write_rows` packs the untouched prefix and
sets `packed_`, and a bf16 append into a packed plane unpacks first.

### Results, exact 8426 prompt, same drafter

| run | prefill | decode | acceptance |
|---|---|---|---|
| 0.14 MTP (8044 prompt, capacity 16000) | 97.4 tps | 2.29 tps | 1.75 |
| **TQ hybrid MTP, full 1542** | **100.1 tps** | **3.31 tps** | 6.05 |
| 0.14 DFlash2, 512 | 92.5 tps | 5.34 tps | 6.41 |
| **TQ hybrid DFlash2, full 1542** | **94.2 tps** | **3.96 tps** | 6.68 |

Quality unchanged: 391 / BANANA / Paris / poem coherent; the exact answer
is character-identical to bf16 control and to 0.14 DFlash2.  The remaining
decode gap to bf16 is exactly the TQ verify dequant (238 vs 123 ms/row).

Package `/tmp/opencode/flm_tq`: `attention_prefill.xclbin` is the base
275995 build, `attention_layer.xclbin` is the TQ4 verify 449242 build
(RTP 57408), wrapper exports `FLM_TQ4=1`, `FLM_TQ4_VERIFY=1`,
`FLM_TQ4_PREFILL_BF16=1`, `FLM_DISABLE_SPECULATION=0`.

## Session 9 (2026-12-11): dequant -- rms off the per-slot path

Peano lowers `aie::parallel_lookup` to a software select tree (the
disassembly has no `vlut`), and replacing it with arithmetic was slower
(1.93 vs 1.82 s/token, no-spec 8.4k context).  The measurable split was:
rms conversion + multiply 0.43 s/token, LUT and loop 1.39.

The rms scale is per key, not per dimension, so it moved out of the
dequant entirely:

* `dequant_slots_lut` / `dequant_slots_v` now store the codebook value
  only (`lookup.fetch(code)`).
* `slot_rms16()` reads the 16 headers from the packed tile **before** the
  dequant overwrites the slots (layout is [dim block 8][16 keys][8 dims],
  so the header of key j is at slot j*8).
* attn_qk multiplies each 16-key score row by that vector before the
  softmax (one bf16 mul per score, same rounding the old per-element
  dequant already had).
* attn_kv scales S0/S1 before the P*V mmul; `filter_even/odd(step=8)`
  already splits keys 0-7 / 8-15, which is the V tile's half order.

Results on the exact 8426 prompt:

| run | verify | decode |
|---|---|---|
| before | 238.2 ms/row | 3.44 tps (MTP), 3.96 tps (DFlash2) |
| after | **191.9 ms/row** | **4.14 tps (MTP), 4.90 tps (DFlash2)** |
| bf16 control | 123.2 ms/row | 6.28 tps (MTP) |

No-spec decode (batch 1): 1.82 -> 1.48 s/token.  Quality unchanged:
391 / BANANA / Paris / coherent poem, exact answer identical.  The base
verify build still compiles to 413354 B, RTP 57344/36864 (non-TQ path
untouched); the TQ4 verify build is 461530 B, RTP 57408.

## Session 10 (2026-12-11): what the verify dequant does *not* cost

Ablations on the no-spec 8.4k path (base 0.166 s/token):

| build | s/token |
|---|---|
| TQ4 verify (rms on scores, committed) | 1.481 |
| dequant bodies empty | 1.287 |
| empty + LUT args/buffers removed (`TQ4_NO_LUT`) | 1.287 |
| full dequant, rope pack disabled | 1.403 |
| LUT buffers padded to 1 KiB (base layout, RTP 58368) | 1.49 |
| base engine + TQ no-LUT kernel | 1.679 |
| TQ engine + TQ kernel | 1.685 |

So the dequant loop itself is ~0.19 s, the rope pack ~0.08, and the
rms-on-scores change is the committed 238 -> 192 ms/row.  The other
~1.0 s is in the TQ xclbin itself, not the engine (base engine + TQ
kernel is the same 1.68), and it survives every one of: empty dequant,
removed LUT arguments and buffers, 1 KiB buffer alignment, no pack.
What remains in the kernel is `slot_rms16`, the score/probability
scaling and `from_domain_rows`; none of them accounts for 1 s by op
count.  Prime suspects are register/stack pressure from the TQ code path
(the qk tile's IRON stack is 1 KiB) changing the whole kernel schedule,
or a Peano scheduling difference between the TQ and base compiles --
needs NPU-side cycle counters or a trace, not more host guessing.

Note while measuring: `-c 32768` reports `context 36864 exceeds the MTP
head's 16384-row layout cap` and silently uses the long-context lookup
drafter.  0.14 at capacity 16000 and our `-c 12288` runs are the real
MTP numbers; anything at 32k labelled "MTP" in an older log is lookup.

### Addendum: DECODE_PROFILE on the NPU verify

`make DECODE_PROFILE=1` plus a `DPROF_B/REPORT` around `verify_mod->run`
gives per-pass device numbers (no-spec, 8490 keys):

| build | attn.dispatch / token | per layer |
|---|---|---|
| bf16 base | 355 ms | 22.2 ms |
| TQ full | 874 ms | 54.7 ms |
| TQ empty dequant + const rms | 585 ms | 36.5 ms |
| TQ empty dequant, scalar rms | 681 ms | 42.6 ms |

So: dequant loop ~193 ms/token, `slot_rms16` ~96 ms, rope pack ~80 ms,
and ~150-230 ms left in the scaling / `from_domain_rows` / schedule.
Note the base no-spec figure is ~0.95 s/token; an earlier 0.166 came
from a spec-on run and is not comparable.

Tried to vectorise `slot_rms16` with two `load_v<64>` + `transpose(8,8)`
(64-vector 16-bit transpose); the header order came out wrong and the
model answered `"3!!!!..."`. Reverted to the scalar strided loads. The
next candidate is a known-good shuffle pattern for every-8th-element,
or writing the 16 RMS values as a contiguous header when packing.

### Addendum 2: vectorised rms extraction is correct but slower

The 16 headers can be extracted with two `load_v<32>(uint32)` and
`transpose(8, 4)`: row 0 is every 4th word, i.e. the 16 headers.  The
16-lane `downshift` + `to_float` path then produced garbage (`"3!!!!"`),
so the shift/convert has to stay scalar C++ on the extracted 16 values --
but with that fix the answer is correct (391 / BANANA / Paris) and the
cost is 1.50 s/token no-spec against 1.48 for the sixteen strided scalar
loads, and 191.6 vs 191.9 ms/row in spec (noise).  Reverted: the scalar
loads win, and in spec the whole extraction is amortised over the pass's
rows anyway.

Conclusion for the remaining ~69 ms/row over bf16: the dequant loop is
~26 ms/row, the rest is the distributed TQ-kernel cost.  Neither is
addressable by micro-optimising one function; the next real step is
either a cheaper dequant structure or the actual 4-bit plane format.

## Session 11 (2026-12-11): M0 -- V is 4-bit, quality holds

M0 from `TQ4_4BIT_PLAN.md`: V moved from `[11-bit rms][5-bit code]` to the
same `[12-bit rms][4-bit code]` slot as K.  The 32-level `CB5` table,
`init_lut5`, `nearest_code5` and all V-specific rms helpers are gone; the
IRON buffer type stays 64 i16 so the RTP is still qk 57408 / kv 36864.

Results on the exact 8426 request:

| | V5 | V4 |
|---|---|---|
| 17*23 / BANANA / Paris / poem | 391, BANANA, Paris, poem | **byte-identical** |
| exact 512 croft | 1497 chars, 5 NOTE | **byte-identical** (4 runs) |
| list-128 | ITEM0001... | **byte-identical** |
| acceptance | 6.20 | 6.20 |
| verify ms/row | 191.3-193.7 | 190.9-193.8 |
| decode tps | 4.10-4.15 | 4.10-4.16 |

The V reconstruction error is real: SNR 25.99 -> 20.28 dB (cos 0.9984 ->
0.9957), but the P*V averaging across keys hides it on every end-to-end
test.  A control run (V4 engine + old V5 xclbin) immediately changes the
answers (393, different poem), which proves the V path is exercised.

Artifacts: `tools/tq4_v4_probe.cpp` (the numerical probe).  The package
`/tmp/opencode/flm_tq` now carries the V4 pair: xclbin 462634 B, engine
1810200 B.
