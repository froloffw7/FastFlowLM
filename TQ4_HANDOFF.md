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

---

## Session 12/13 (2026-12-14): plane4 — 4-bit format, productionization, final exact A/B vs 0.14

### Format as built

The real 4-bit KV plane is packed per layer in 16-key groups.  Each group has
two 2-head columns: 4096 B of 4-bit codes (`[key16][head2][128 B]`, low nibble
= even dim) followed by 128 B of rms (one **4-byte word slot per key/head**,
u16 in the low half: 64 B per head, 2 heads):

```
column = codes 4096 B | rms 128 B          -> 4224 B per 16-key chunk
group  = 2 columns                          -> 8448 B per 16 keys
plane  = MAX_L * 528 B; K + V = 1056 B/key  -> 4.125 bit/element
```

1056 B/key is **3.88x smaller** than the 4096 B/key bf16 / V4-slot cache
(8426 rows = 8.49 MiB per layer, 135.8 MiB for 16 layers vs 526.6 MiB for
V4).  The earlier Fix-A layout was 1040 B/key with a 2-B rms field
(4160 B/chunk, 8320 B/group), which is the `4160` in the chunk pair
`4160/4224 B`; it is gone.

### Bugs found and fixed on the way

- **Word-aligned DMA (rms slot).** `npu_dma_memcpy_nd(elem_size=1)` folds
  offsets/strides to 32-bit words (`>>2`).  With the 2-B rms slot, ragged
  appends at `ctx % 16` = 9 or 15 dropped bytes (probe: 36/32 bad, e.g.
  18 B -> 16 B) and the model degraded after ~6 tokens.  Making the rms slot
  one 4-B word (`4224`-B chunk, `8448`-B group, `rms_at = group + (h/2)*4224
  + 4096 + (h%2)*64 + (t%16)*4`) makes every per-key offset and run
  word-aligned; append probe is byte-exact for `ctx%16` 0/8/9/14/15.
- **V tile layout (`expand_codes_v`).** `attn_kv` expanded V codes with
  `expand_codes`, which writes the **K** geometry `[db8=32][key16][8]`, while
  `attn_fv` reads V as `[half=2][db8][key8][8]` (same as the V4 memtile
  `v_order`).  Each output dim block took source blocks `j/2` and `j/2+16`
  instead of `j`, flattening attention (layer-3 h2 matched the "V = 0" row).
  New `expand_codes_v` writes the V geometry: layer-3 `Y cos` 0.99334 ->
  **0.99993** (ctx 25..45 0.99987..0.99997), BANANA fixed, exact-512
  byte-identical.  The CT expand was then vectorised (one `uint32` load,
  four lookups in a 1 KiB compile-time byte -> centroid-pair table, 256-bit
  stores): 8.4k verify 336.9 -> **200.2 ms/row** (V4 193.8), exact-512
  unchanged.
- **`nearest_code` rounded up.** The verify/rope kernel's binary search was
  a `lower_bound`, so device-packed decode rows differed from the host
  packer on 49.6% of dimensions (SNR 20.25 -> 14.54 dB).  Adding the
  comparison with the previous centroid matches the host `tq4::nearest`
  (0 differences on 512k values, kernel SNR 20.25 dB).
- **CB4 bf16 table.** The kernel's float `CB4` was the Lloyd-Max fit rounded
  to 5 digits, up to one bf16 ulp away from the bf16 LUT the dequantiser
  returns; 0.14% of codes moved to a neighbour.  Using the exact bf16
  centroid values for `CB4` gives 0 differences vs host on 512k values and
  slightly better acceptance (1542: 6.03 -> 6.10).
- **Staging BO (P0, `356ec7d3`).** `npu_attn_layer` used to hold both the
  4096 B/key bf16 staging `cache_` and the 1056 B/key plane `cache4_`
  (5152 B/key = 1.26x V4) because `to_packed()` never released `cache_`.
  Plane4 now allocates only `cache4_` lazily and starts `packed_=true`;
  `_ensure_staging()` recreates staging on demand for every bf16 consumer
  (`to_bf16`, `read_rows`, `zero_rows`, `mirror_from_cpu`, `append_rows`,
  `quantize_rows`, `_read_plane`, `set_max_length`), and `to_packed()` /
  plane4 `write_rows()` release it after `cache4_.sync_to_device()`.  V4 /
  16-bit path untouched; `FLM_PLANE4_DUMP_ROWS` keeps staging for its debug
  check.  `-c 12288` (MAX_L=16384) fresh server: VmSize 38,017,196 kB vs V4
  38,787,696 kB (**-752.4 MiB**), `/dev/accel/accel0` mapped 18,832,384 kB
  vs 19,602,432 kB (-752.0 MiB); KV BO = 272 MiB aligned (264 MiB nominal)
  vs 1024 MiB V4.

### Productionization

- **RTP slot (`a1f823d1`).** Plane4 has its own build unit
  `Qwen3_8/gated_attention_verify_plane4` (`-DPLANE4_KV -DTQ4_KV`, own
  `build/`), artifact `attention_layer_plane4.xclbin` (475434 B, md5
  `47dfc31f`) in `kernel_assignment.json/.md`, `src/xclbins/Qwen3.8-27B-NPU2/`
  and `activate.sh`.  `attn_rtp_addresses::plane4()` locks **qk 43008 /
  kv 20768**; `bitstream.mk` gates all three designs (57344/36864,
  57408/36864, 43008/20768), and `rtp_addresses.lock.txt` holds the plane4
  stanza.  `FLM_Q38_PLANE4_RTP` is only a logged debug override; the flag
  `FLM_TQ4_PLANE4=1` picks the file, every load logs
  `attention verify: attention_layer_plane4.xclbin, RTP qk 43008, kv 20768`,
  and a missing plane4 file throws by name.  Package `/tmp/opencode/flm_p3`
  carries lib md5 `04a7e0e8`, plane4 xclbin `47dfc31f`, wrapper exporting
  `FLM_TQ4_PLANE4=1` with no RTP env.
- **Split >16k replay (`fd6a3f6b`).** A straddling append owns 12 of the 16
  shim BD ids (`{2,3,4,5,6,7,9,10,11,12,14,15}`); split replay used 8 ids
  including four shared ones (12+8 > 16, safe only because the append is
  drained first).  Split replay now uses **two ranges per stream on the four
  remaining ids `{0,1,8,13}`**, group = `2*bd_cap` = 2046 chunks = 32736
  rows; descriptor count unchanged (four ranges/stream/token at any depth).
  The map lives in `q38npu::attn_bd` with `static_assert` on the totals and
  disjointness; `FLM_Q38_REPLAY_BD_CHUNKS` hook and
  `FLM_Q38_LOG_REPLAY_SPLIT=1` log line kept.  Gates: 16368/16376 (-c 16384)
  = 1024 chunks, 2 ranges, 1 group, all 16 `ctx%16` covered, `KIWI-7391`;
  32760 (-c 32768) = 2048 chunks, 3 ranges, 2 groups, `KIWI-7391`; split
  hook at `-c 512` byte-identical.
- **Snapshots bf16 + format tag (`5aa9b175`).** Prefix snapshots remain
  bf16, but `write_rows` no longer does `to_packed()` + `to_bf16()` (which
  re-quantised the untouched prefix via a second full pass); it packs the
  snapshot rows straight into `cache4_` with
  `pack_plane_bf16(..., t0=from)` and leaves `packed_=true`.  `read_rows`
  decodes only `[from,to)` via `unpack_plane_bf16(..., t0=from, n)`.
  `hybrid_engine_state::kv_format`/`kv_source` carry `"BF16"/"V4"/"P4"`
  (`0x42463136` / `0x5634` / `0x5034`) and `qwen38_state_fits` requires the
  exact pair, so a state of another format (or a pre-tag state) is refused
  instead of read as the same row width.  Host gate: 15 sub-ranges
  byte-exact, sentinels + 835 neighbour row hashes unchanged, `pack ->
  unpack -> pack` moves 0 of 128000 code bytes.  NPU: prefix save/resume
  after prefill and after decode (`FLM_Q38_STATE_FROM_PLANE=1`) cold = warm
  `KIWI-7391` md5 `724f7802`; grow/MAX_L (`-c 512` -> `/set ctx-len
  12288`, temp 0) keeps contents (`391` -> `391`); `clear_context` ok.
- **M6 / P0 numbers (`7d82cac7`, `356ec7d3`).** `devkit_check.py` ok,
  349 devkit tests OK, clean `FLM_USE_HRX=1 make -j8 CXX=g++-15` PASS, host
  `tq4_plane4_test` M2 GATE PASS.  Quality: `17*23` `391`, BANANA
  `2 + 2 is 4.` + `BANANA` (wording differs from V4's `=`, both correct),
  Paris, coherent poem; exact-512 md5 `0e6395ad` and exact-1542 md5
  `14501c87` byte-identical to V4; Count 12x12 near-tie drift remains P2.
  M6 perf at 8.4k (`-c 12288`, MTP head): prefill neutral (84.28 s /
  99.98 tps vs V4 84.27 s / 99.99 tps), decode 3.92 / 3.81 tps vs V4
  4.08 / 4.01 tps, verify 201.0 / 205.2 ms/row vs V4 193.9 / 195.0, base
  bf16 6.30 tps / 120.2 ms/row; `-c 32768` MTP head off (lookup drafter):
  plane4 `lp_32760` 0.26 tps `KIWI-7391` vs V4 flag-off 0.13 tps
  `KIWI//////`, 32041-token prompt `KIWI-7391` + coherent 2-line poem.
  Default V4 (flag off, RTP 57408/36864, xclbin 66687b82) and non-TQ base
  (RTP 57344/36864, xclbin a14b3226) untouched and green.

### Final A/B on the exact croft request (2026-12-14)

Request: `/tmp/Comparación/croft/0.14(mtp).messages.json` packaged as
`/tmp/opencode/croft_exact_mtp.json`, `croft_exact_dflash.json` (max_tokens
512) and `*_full.json` (max_tokens 16384, stops at 1542); prompt_tokens
8426 (8422 template + 4), temperature 0, request `model` matches the served
model (`qwen3.8-mtp:27b` / `qwen3.8-dflash2:27b`).  One fresh server per
cell, one instance at a time, ports 52801-52813, `--pmode performance`,
`FLM_SPEC_PROFILE=1` for plane4/V4.  All servers were killed
TERM -> KILL; after every cell no `flm-real`/`flm serve` was left and
`/dev/accel/accel0` was present.

Packages: plane4 `/tmp/opencode/flm_p3` (lib `04a7e0e8`, plane4 xclbin
`47dfc31f`/475434 B, every log line RTP 43008/20768); V4 context
`/tmp/opencode/flm_tq` (lib `fbdd256b`, xclbin `66687b82`/463146 B);
**0.14 upstream `/opt/fastflowlm/0.14`** (`flm version` = `FLM v1.0.14`,
flm-real md5 `bee3e26c`, lib md5 `288ace27`, attention_layer xclbin
`a14b3226`/413355 B, stock wrapper, no TQ/plane4).  0.14 at `-c 32768`
prints `[WARNING] Qwen3.8 holds at most 16377 tokens; context length 32768
lowered to 16377` and runs with capacity 16377; plane4 runs the requested
32768.  The exact request (8426 + 1542 = 9968 tokens) fits in both, so the
throughput/quality A/B is valid, but the 32768 memory row is not
capacity-matched (0.14 is clamped); `-c 12288` is the matched memory row.

| mode / ctx | max -> comp | impl | prefill tps (s) | decode tps (s) | acceptance | verify ms/row | finish | answer md5 |
|---|---|---|---:|---:|---:|---:|---|---|
| MTP `-c 12288` | 512 -> 512 | **plane4** | 107.24 (78.57) | **3.921** (130.59) | 6.10 / 87.1% | 200.6 | length | `0e6395ad` |
| MTP `-c 12288` | 512 -> 512 | 0.14 | 94.26 (89.39) | **5.978** (85.65) | 6.10 / 87.8% | — | length | `0e6395ad` |
| MTP `-c 12288` | 512 -> 512 | V4 | 99.36 (84.80) | 4.103 (124.80) | 6.10 / 87.8% | 192.9 | length | `0e6395ad` |
| MTP `-c 12288` | 16384 -> 1542 | **plane4** | 105.93 (79.54) | **3.819** (403.74) | 6.05 / 86.4% | 204.5 | stop | `14501c87` |
| MTP `-c 12288` | 16384 -> 1542 | 0.14 | 94.83 (88.86) | **5.866** (262.86) | 6.05 / 86.4% | — | stop | `14501c87` |
| MTP `-c 12288` | 16384 -> 1542 | V4 | 99.17 (84.96) | 4.025 (383.15) | 6.08 / 86.8% | 194.0 | stop | `14501c87` |
| DFlash2 `-c 32768` | 512 -> 512 | **plane4** | 96.98 (86.89) | **4.675** (109.51) | 6.51 / 93.7% | 202.1 | length | `0e6395ad` |
| DFlash2 `-c 32768` | 512 -> 512 | 0.14* | 96.45 (87.36) | **5.525** (92.68) | 6.41 / 92.1% | — | length | `0e6395ad` |
| DFlash2 `-c 32768` | 512 -> 512 | V4 | 97.38 (86.53) | 4.882 (104.87) | 6.51 / 93.7% | 193.6 | length | `0e6395ad` |
| DFlash2 `-c 32768` | 16384 -> 1542 | **plane4** | 91.08 (92.51) | **4.690** (328.81) | 6.68 / 95.5% | 204.3 | stop | `14501c87` |
| DFlash2 `-c 32768` | 16384 -> 1542 | 0.14* | 97.69 (86.25) | **5.577** (276.50) | 6.52 / 93.2% | — | stop | `14501c87` |
| DFlash2 `-c 32768` | 16384 -> 1542 | V4 | 97.78 (86.17) | 4.923 (313.21) | 6.68 / 95.5% | 194.6 | stop | `14501c87` |

`0e6395ad` = `0e6395ad974bd16c37d99d242a35ca8d`; `14501c87` =
`14501c87f14ef713bdb44678db969861`.  `*` 0.14 DFlash2 capacity clamped to
16377.  Prefill in this single-run matrix is noisy (91-107 tps across the
cells; matched M6/P0 runs had plane4 99.98 vs V4 99.99 and 107.22 vs 107.65
tps, i.e. neutral); do not read the prefill column as a plane4 win.

Fresh-server memory before the request (VmSize / VmRSS / `/dev/accel/accel0`
mapped):

| ctx / mode | plane4 | 0.14 | V4 |
|---|---|---|---|
| `-c 12288` MTP | 38,017,196 / 17,037,916 / **18,832,384 kB** | 38,762,812 / 17,017,556 / 19,602,432 kB | 38,787,184 / 17,035,816 / 19,602,432 kB |
| `-c 32768` DFlash2 | 40,903,040 / 17,912,256 / **20,226,048 kB** | 41,304,060 / 17,887,284 / 20,652,032 kB* | 42,639,708 / 17,909,940 / 21,962,752 kB |

At `-c 12288` plane4 is **-752 MiB** mapped vs both 0.14 and V4 (`VmSize`
-728.1 MiB vs 0.14, -751.9 MiB vs V4); at `-c 32768` plane4 is -1696 MiB
mapped vs V4 and -416 MiB vs 0.14 even though 0.14 is clamped to 16377
tokens (2x less context).  Nominal format KV BO at MAX_L=16384: plane4
264 MiB / 272 MiB aligned vs 1024 MiB V4/0.14, 16 layers.

Quality / coherence: all six 512 runs are byte-identical, 1497 chars /
2272 B, 24 lines, 5 `<<<NOTE` fences (4 closed, truncated at token 512),
first 120 chars `Принял, делаю только аннотации (без правок). Прогоняю файл
по блокам.\n\nПара замечаний по началу:\n\n<<<NOTE word-switcher.`, last
120 `, KEY_W, KEY_X, KEY_Z`, но в комментарии (строка 203) упомянуты
Backspace/V/W/X/Z. Лишние KEY_A/KEY_E — опечатка или`.  All six 1542 runs
are byte-identical, 4905 chars / 7624 B, 65 lines, 13 closed `<<<NOTE`
fences, finish `stop`, ending `... по любому из пунктов предложил
конкретную правку?`; coherent Russian code review of `word-switcher.cpp`,
no replacement characters, best-of-all formats/modes both MTP and DFlash2.
Thus plane4 preserves 0.14/V4 output byte-for-byte on the exact request.

**Verdict.** Plane4 is production-ready and its memory claim is real
(4.125 bit/element, 1056 B/key = 3.88x smaller, -752 MiB measured at equal
`-c 12288`).  At 8.4k exact decode it is slower than bf16 0.14 by ~34-35%
(MTP: 3.92/3.82 vs 5.98/5.87 tps) and ~15-16% (DFlash2: 4.68/4.69 vs
5.52/5.58 tps), and 4-5% slower than V4 TQ4 slots (verify 200-204 vs
193-195 ms/row); prefill is neutral.  Its win is at long context: 32k
prompt answers `KIWI-7391` at 0.26-0.30 tps vs V4 flag-off 0.13 tps with
`KIWI//////`, while 0.14 refuses >16377 tokens; quality is byte-identical
on the exact 512/1542 request.

Logs: `/tmp/opencode/ab_final/` — `run_case.sh`, `manifest.txt`,
`results.tsv`, and per cell `*_server.log`, `*.out.json`, `*.answer.txt`,
`*_summary.txt`, `*_profile.txt` (acceptance + `FLM_SPEC_PROFILE`
breakdown + verify ms/row), `*_mem.txt`.  Cells: `p4_mtp_512/1542`,
`o14_mtp_512/1542`, `p4_df_512/1542`, `o14_df_512/1542`,
`v4_mtp_512/1542`, `v4_df_512/1542`.

### Residuals (P2)

1. **Count 12x12 near-tie drift** vs V4/base
   (`1 2 3 4 5 5 7 7 9 9 11 12`): proven not structural — append and
   prefill are at the format floor, layer-3 `Y cos` 0.99993, difference is
   the last bits of rms width amplified by the bf16 path; the lever if
   needed is C16 (5 bit/element, 1280 B/key), not a plane4 bug fix.
2. **`decode_window()` (32768) not retuned; 100k cycle not run.**  With 4x
   less KV traffic the crossover may move up; M6/P0 covered 16k/32k prompts
   and splits, not >32k or 100k.
3. **HRX model-reuse cache** retains freed native buffer mappings in process
   `VmSize` after the first request by design (logical plane4 KV BO stays
   1056 B/key and subsequent requests reuse it without growth); fresh-load
   measurement above is the clean KV memory number.

## Session 14 (2026-12-15): TQ vs 0.14 answers differ -- near-tie flips

Run: croft request 8193 tokens, `qwen3.8-dflash2:27b -c 16000`, temp 0,
`/tmp/Comparación/TQ/{0.14(drafter),TQ}.flm/.txt`.  The two prompts are
identical (prompt sections byte-identical; only the timestamp differs).

- **Our bf16 control (FLM_TQ4=0) matches 0.14**: its 96-token reply is a
  prefix of 0.14's full answer (same intro, first `NOTE
  word-switcher.cpp:35`, 316 chars).
- **Plane4 reproduces TQ.txt**: 96-token prefix, same intro, first note
  `word-switcher.cpp:127`.
- V4 (16-bit slot) diverges even earlier in the intro.  All builds are
  deterministic with themselves; the difference is the finite KV
  quantization error (~20 dB SNR, 4-bit codes), not engine/template/drafter.
- `FLM_SPEC_MARGIN=1` (new, `qwen3_8mtp_npu.cpp`) prints the top-1/top-2
  logit gap of every verify row.  The verify logits are bf16-precision;
  on this prompt the gaps from the first cycles are 0.0, 0.0625, 0.125,
  0.25 (bf16 ULP at magnitude 8-16), and the tied pairs are unrelated
  tokens (e.g. `<<<` vs `Н`, ` —` vs ` не`, ` комментарий` vs ` comment`).
  The 4-bit KV noise exceeds these gaps, so greedy argmax flips at the
  first tie and the note order/subset follows a different-but-coherent
  path (0.14: 16 notes in line order, 2081 tok; TQ: 17 notes, 2088 tok,
  both comment-only, 0 edits, finish stop).
- The earlier exact 8426 request had no early tie: plane4/V4/0.14 were
  byte-identical for 1542 tokens.  Equality with 0.14 on an arbitrary
  prompt is only guaranteed by bf16/base KV; C16 (5-bit) reduces noise
  slightly but cannot remove greedy near-tie flips.

## Session 15 (2026-12-17): code-review fixes for plane4 host state and guards

Commit `9bbbfebf` (`TQ4 plane4: harden grow, snapshots, state bounds and
kernel guards`, 14 files).  Quantization, IRON buffers and xclbins are
unchanged; plane4 xclbin remains md5 `47dfc31f`, RTP `43008/20768` (V4
`57408/36864`).

- **Grow (`set_max_length`).**  `old_plane` now comes from each layer's own
  `plane_rows_`, captured before `eng_->grow()`: layers 2..16 see the already
  grown shared layout, so taking the pitch from `eng_->t` made
  `old_plane == new_plane`.  Plane4 carries whichever copy is the truth into
  fresh staging at the new pitch, recreates `cache4_`, and restores
  `packed_` (packed repacks and releases staging again; a `packed_ == false`
  staging cache stays bf16).  V4/base copy K and V planes separately using
  old/new pitch.  Live gate: plane4 and V4 both `-c 512` ->
  `/set ctx-len 12288` -> `Context grown to 16384; caches were resized in
  place and keep their contents`, `391` -> `391` (`/tmp/opencode/grow_fix.log`,
  `/tmp/opencode/grow_fix_v4.log`).
- **Snapshots / state safety.**  Plane4 `write_rows()` pulls
  `cache4_.sync_from_device()` before packing `[from,to)` so `sync_to_device()`
  preserves device-written rows `[0,from)`, rejects `from > seen_`, and
  advances the cursor for rows written contiguously; `read_rows()` validates
  `[from,to)` on both packed and staging paths; `append_rows()` publishes
  `packed_ = true` only after the BO upload succeeds.
- **State validation.**  `qwen38_state_fits()` takes `max_length` from
  `attn_engine::t.MAX_L` through `layer_stack::attention_max_length()` and
  rejects `context_length > max_length` or `kv_from < 0` before any
  delta/attention layer modification.  Plane4 configuration/file checks treat
  `plane4_dump()` on the same terms as `plane4()`.
- **ABI/ODR.**  `src/include/utils/hybrid_state.hpp` synced with
  `flm-dev-kit/FLM_DLL/include/utils/hybrid_state.hpp` (copyright header and
  `virtual ~hybrid_engine_state() = default;`).
- **Kernel guards/comments.**  `rope.cc` rotates q under `PLANE4_KV` as well
  as `TQ4_KV`; `attn_kv.cc` has a compile-time `#error` for
  `TQ4_KV`/`PLANE4_KV` with Chess (`__chess__`) because the Chess `attn_fv`
  branch lacks V-rms; plane4 Makefile comment clarified; stale layout comments
  corrected to 1056 B/key, 4224/8448 B chunks/groups and 64-B rms; unused
  wrong `PLANE4_RMS_HEAD_STRIDE = 32` removed.

Gates: clean engine rebuild with `FLM_USE_HRX=1 make -j8 CXX=g++-15`
(lib md5 `7829942aa26fffb23bbefdd69885c377`, also installed into
`/tmp/opencode/flm_p3` and `/tmp/opencode/flm_fix_live`), host
`tq4_plane4_test` `M2 GATE: PASS`, `devkit_check.py` ok, `git diff --check`
clean.  Live plane4 full gate `/tmp/opencode/fixlive_gate.log`: load line
`attention_layer_plane4.xclbin, RTP qk 43008, kv 20768`; q17 `391`; BANANA
`2 + 2 is 4.` + `BANANA`; Paris `Paris`; croft512 prompt 8426 completion
512, decode 3.791 tps, md5 `0e6395ad974bd16c37d99d242a35ca8d`, finish
`length`; observed verify 128.5-129.8 ms/row in that run.

## Session 16 (Merge upstream 1.0.16/1.0.17)

Merged upstream `be2ecd04` (`chore/bump-1.0.17`, merge-base `2a29fac1`) into
`tq4-kv` (`HEAD` before merge `26c0c289`; backup branch/tag
`backup/tq4-kv-pre-1.0.17`) with `git merge --no-ff --no-commit be2ecd04`.
Pre-existing untracked files (`MERGE_WITH_UPSTREAM_0.16.md`, the three
`gated_attention_verify/iron/probe_*_aie.py` scripts, `opencode.jsonc`,
`strace.sh`, `src/xclbins/Qwen3.8-27B-NPU2/attention_prefill_lq8.xclbin`)
were preserved.

- **Registries.** Resolved `build_units.json` on the upstream basis (removed
  duplicate `Qwen3_5/decode_switches` / `vision_switches`, kept
  `dflash2_layer`, `verify_switches`, `prefill/vision_switches_acc16`) and
  retained `gated_attention_verify_plane4`, `gated_attention_prefill_lq8`,
  `gated_attention_prefill_headpar`. `kernel_assignment.json/.md` and
  `rtp_addresses.lock.txt` kept the plane4 slot and `43008/20768` stanza;
  `python3 -m json.tool` passes.
- **Host / server.** `utils.hpp` keeps `steady_clock` and upstream
  `find_model_list(bool quiet)`; `src/src/main.cpp` has the updated call.
  `rest_handler.cpp` keeps `adopt_legacy_top_level_system()` and the closing
  timestamp log inside upstream `run_chat_turn`, using `current_chat_tag()`.
- **gate_delta_net_verify.** Combined `Q4K_MAC_LEGACY`/`STREAM_ONLY` with
  upstream `QWEN3_5_4B`, `Q4K_V2`, `Q4K_V3`, `Q4K_SKIP_MATH`; `proj_main.cc`
  keeps the buffer-less default path and allocates V3's pass-A scratch only
  for `Q4K_V3 && Q4K_V2`; `q4_core.h` has no `_Q4K_x_bf16_L` ambiguity. Kernel
  compile passes for default, `Q4K_V2=1 Q4K_V3=1`, and `Q4K_MAC_LEGACY=1`.
- **Attention verify.** Preserved every `PLANE4_KV`/`TQ4_KV` branch, locks 8/9,
  codes/rms and the Chess `#error`; upstream `ATTN_G` edits apply only to the
  plain bf16 path (TQ4/plane4 keep the shipped non-fused Peano `attn_fv`).
  Added compile-time guard (`kernels/aie_array_layout.h`:
  `(PLANE4_KV || TQ4_KV) && defined(ATTN_G) && ATTN_G != 1` -> `#error`) and
  the matching Python early guard in `iron/constants.py`. TQ4 kernel compile
  passes; guard test fails with the expected `#error` at `ATTN_G=2`.
- **Limits.** `qwen3_8mtp_npu` keeps `max_context() = 130944` (`MAX_L`) and
  `decode_window() = 32768`; no `16377` clamp.

Gates: no conflict markers (`git diff --check` reports only upstream
whitespace/CRLF); `devkit_check.py` ok and 357 `test_devkit_*.py` tests OK;
engine clean rebuild (`FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15`,
`libqwen3_8mtp_npu.so` md5 `426e5b52dbdd8e23c1d3304d27281b5d`) installed into
`/tmp/opencode/flm_p3` (previous saved as `libqwen3_8mtp_npu.so.pre-merge-1.0.17`);
`src/build` Ninja build ok; host `tq4_plane4_test`: `M2 GATE: PASS`.
Control plane4 xclbin rebuild passes the RTP gate (`qk 43008 / kv 20768`) and
all seven kernel object md5s equal a `HEAD` control build; artifact size is
475434 B. Rebuilt `layer.xclbin` md5 varies per `aiecc.py` run (UUID/timestamp
plus nondeterministic code bytes even on repeated identical builds); shipped
`src/xclbins/Qwen3.8-27B-NPU2/attention_layer_plane4.xclbin` is unchanged at
md5 `47dfc31f2f0078a3a0416b282fc0d3ca` / 475434 B.
Live NPU smoke (`/dev/accel/accel0` present, strictly one instance at a time,
no `flm-real`/`flm serve` left after each run) passed against `/tmp/opencode/flm_p3`:
- plane4 server gate `/tmp/opencode/merge16_plane4_gate.log`: load line
  `attention_layer_plane4.xclbin, RTP qk 43008, kv 20768`; q17 `391`;
  BANANA `2 + 2 is 4.` + `BANANA`; Paris `Paris`; croft512 prompt 8426
  completion 512, decode 3.853 tps, md5 `0e6395ad974bd16c37d99d242a35ca8d`,
  finish `length`; verify 130.3-133.4 ms/row.
- plane4 grow `/tmp/opencode/merge16_grow_plane4.log`: `-c 512` ->
  `/set ctx-len 12288` -> `Context grown to 16384; caches were resized in
  place and keep their contents`, `391` -> `391`, RTP 43008/20768.
- V4 `FLM_TQ4_PLANE4=0` server gate `/tmp/opencode/merge16_v4_gate.log`:
  load line `attention_layer.xclbin, RTP qk 57408, kv 36864`, q17 `391`,
  BANANA `2 + 2 = 4.` + `BANANA`, Paris `Paris`; grow
  `/tmp/opencode/merge16_grow_v4.log`: `391` -> `391` with the same
  `Context grown to 16384...` message, RTP 57408/36864.

## Session 17 (2026-12-17): common TQ4 layer (host / kernels / IRON)

Extracted the Qwen3.8 TQ4/plane4 implementation into a reusable common layer
without changing plane4's format, byte layout, RTP pairs, xclbin names/slots,
env flags or Qwen3.8 bitstreams. No port to `qwen4_moe_npu` (compatibility
proved by the geometry-parameterised host test + kernel/IRON parameterisation
and `TQ4_COMMON.md`).

### Commits

- `000c0a9b` **TQ4 common host codec.** New `FLM_DLL/include/tq4/{tq4.hpp,
  tq4_plane4.hpp}`: model-independent codebook/WHT/nearest/pack/unpack,
  16-bit RMS (`16/65535`), `plane4_layout<DH, KV_HEADS, 16, 2>` (and alias
  `plane4_format`) with generic addressing/pack/unpack/bf16 staging and
  sub-range `t0/n`; `kv_layer_idx`/`kv_layer_idx_of` helpers (Qwen3.8
  `il%4==3` -> `0..15`; Qwen4 40 layers -> `0..9`). Qwen3.8 keeps thin
  adapters in `verify/npu/{tq4.hpp,tq4_plane4.hpp}` + legacy `tq4_plane.hpp`
  (V4 slot codec). `tq4_plane4_test.cpp` generalised to `256x4` (1056 B/key),
  `256x2` (Qwen4 geometry, 528 B/key), `128x2`, `128x4`: layout tiling,
  contract addresses, pinned golden + independent O(n^2) reference, nibble
  spike, round-trip SNR/cos, boundaries/zero/sentinel, bf16 staging,
  sub-range byte-exactness/neighbours (M2 GATE PASS).
- `d0d3ee68` **TQ4 common AIE kernels.** New
  `FLM_Xclbin/common/kernel/tq4_aie_common.h` (namespace `flm::tq4`,
  `geometry<DH, KEYS, DB, L_ROWS, RMS_SLOT_BYTES, ROTARY_DIM>` and
  `rope_geometry<DH, ROTARY_DIM, VEC>`): LUT init/dequant, slot rms,
  expand_codes/_v, rms16_plane4, packers/codebook/nearest_code,
  from_domain_rows/rotate helpers, shared rms-on-scores/probs hooks
  (`scale_scores_by_rms`, `scale_probs_by_rms`). Qwen3.8
  `verify/kernels/tq4_aie.h` and `prefill/kernel/tq4_aie.h` are thin
  adapters (emitted-function macros keep codegen identical); `attn_qk.cc`/
  `attn_kv.cc` call the shared hooks, `rope.cc` uses `rope_geometry` for
  partial RoPE (Qwen3.8 actual `ROPE_DIM=64`, codec WHT spans `DH=256`).
  Both `makefiles/kernel.mk` add `-I common/kernel` + header dependency.
  Gate: base/TQ4/plane4 all 21 kernel `.o` md5s identical to pre-refactor
  baseline; RTP gates `57344/36864`, `57408/36864`, `43008/20768`; plane4
  xclbin 475434 B; prefill kernel builds (default/TQ4); alt geometry
  `DH=128/64, ROTARY_DIM=32` compiles.
- `3e030ce2` **IRON TQ mode.** New `FLM_Xclbin/common/iron/tq4.py`:
  `TQMode`/`tq_mode_from_env` (plane4 > TQ4 > base, `ATTN_G==1` guard),
  `TQGeometry` parameterised by `head_dim`/`kv_heads`/`keys_per_chunk=16`/
  `heads_per_col=2`/`rms_slot=4`/`l_tokens=8` with `num_cols=kv_heads//2`,
  packed tile types, LUT pair buffers `mem_bank` 0/3, CT/memtile buffer
  factories preserving declaration order, descriptor split/10-bit/word-
  aligned helpers and lock-chain constants. Qwen3.8 `constants.py`,
  `attn.py`, `RoPE.py`, `layer_aie.py` use it (attention columns from
  `num_cols`; Qwen3.8 stays 2 columns x 2 CUs). Gate: `layer.mlir`,
  `input_with_addresses.mlir`, `rtp_addresses.txt` and extracted buffer maps
  byte-identical to baseline for base (253 buffers)/TQ4 (269)/plane4 (301);
  RTP pairs unchanged; plane4 xclbin 475434 B; geometry self-check 70/70
  (256x4, 256x2, 128x2, 128x4); `bitstream.mk` tracks `common/iron/*.py`.
- Phase 4 (this commit): `TQ4_COMMON.md`, `kv_layer_idx` checks in host test,
  final gates and this handoff.

### Final gates

- Host: `tq4_plane4_test` `M2 GATE: PASS` (all four geometries + mapping);
  `devkit_check.py` ok; 357 `test_devkit_*.py` tests OK; engine clean build
  `FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15` ok, lib md5
  `9af5a2dd4660d048c11382be21ce0a5e`.
- Kernel/bitstream: `.o` md5 21/21 MATCH; RTP base/TQ4/plane4 pass and match
  lock `b68d5d6f…`; plane4 xclbin 475434 B (md5 non-reproducible); no writes
  to `src/xclbins/` or `rtp_addresses.lock.txt`.
- NPU (single instance, `/tmp/opencode/flm_final_p3` with new lib,
  `/tmp/opencode/flm_final_base` for base; `FLM_Q38_PLANE4_RTP` unset):
  - plane4: load line `attention_layer_plane4.xclbin, RTP qk 43008, kv 20768`;
    `391`; BANANA `2 + 2 is 4.` + `BANANA`; Paris; exact-512 md5
    `0e6395ad…`, decode 3.878 tps; exact-1542 md5 `14501c87…`, decode
    3.821 tps; verify 128.2–205.0 ms/row (`/tmp/opencode/final_plane4_gate.log`).
  - V4 (`FLM_TQ4_PLANE4=0`): RTP `57408/36864`; same answers/md5s; decode
    4.083/4.015 tps; verify 130.2–194.9 ms/row
    (`/tmp/opencode/final_v4_gate.log`).
  - base (`FLM_TQ4=0`, base xclbin `a14b3226…`): RTP `57344/36864`; `391`,
    BANANA `2 + 2 = 4.` + `BANANA`, Paris; exact md5s identical; decode
    6.307/6.058 tps; verify 99.1–123.5 ms/row
    (`/tmp/opencode/final_base_gate.log`).
  - grow (`-c 512` -> `/set ctx-len 12288`): plane4 and V4 both
    `Context grown to 16384; caches were resized in place and keep their
    contents`, `391` -> `391` (`/tmp/opencode/final_grow_all.log`).
  - After every run no `flm-real`/`flm serve` left, `/dev/accel/accel0`
    present. Sequence paths were not changed, so >16k split/prefix
    save-resume smoke was not rerun.
- Docs: `TQ4_COMMON.md` (common vs Qwen3.8-specific map, geometry table,
  new-model checklist, `qwen4_moe_npu` note, limitations).

## Session 18 (2026-12-17): `qwen4_moe_npu` host plane4 KV cache (Case A)

Реализован Вариант А для `qwen4_moe_npu`: host plane4-кэш KV на общем
`tq4/tq4.hpp` + `tq4/tq4_plane4.hpp`, без изменений xclbin/RTP и без
изменения базовой bf16-ветки при выключенных флагах. Один коммит после
зелёных гейтов: `TQ4 qwen4_moe: host plane4 KV cache (Case A)`.

### Изменения

- Новый адаптер `FLM_DLL/detail/qwen4_moe_npu/qwen4_moe_tq4.hpp`:
  `plane4_layout = flm::tq4::plane4_layout<DH, NKV>` (`DH=256, NKV=2`,
  `static_assert` на `NUM_COLS=1`, `CHUNK_BYTES=4224`, `KEY_BYTES=264`,
  `LAYER_KEY_BYTES=528`), флаги `FLM_TQ4=1` + `FLM_TQ4_PLANE4=1`
  (plane4 только при обоих; предупреждение при `PLANE4` без `TQ4`),
  обёртка `kv_layer_idx(il)` над `flm::tq4::kv_layer_idx(il, 4)` и
  построчный `unpack_row_k_bf16`/`unpack_row_v_bf16` через общий
  `unpack_row4` (без `#pragma omp`).
- `model::state` (`qwen4_moe_forward.cpp`): логический `max_len` +
  `plane_rows = ((max_len + 15) / 16) * 16`; при plane4 `kc[10]/vc[10]`
  остаются пустыми, вместо них `p4_kv[10]` (`lay.total` на слой, K-плоскость
  затем V), `p4_lay`, `plane_rows`; ленивые буферы на один текущий слой:
  `p4_stage_k/v` (bf16 staging), `p4_scratch_k/v` (компактный gather),
  `p4_write_k/v` (bf16-строки для упаковки).
- `set_max_length()` при plane4 сохраняет существующие строки при смене
  `plane_rows`: копирует префикс K/V-плоскостей (`min(old_plane,new_plane)`
  байт), т.к. группировка 16-key чанков не зависит от высоты плоскости;
  меняется только смещение `v_plane`.
- Snapshots (`qwen4_moe_host.hpp` ABI не менялся): `save()` распаковывает
  `[kv_from, length)` plane4 в bf16 `out.kc/out.vc` через общий
  `unpack_plane_bf16/v_bf16`; `load_rows()` проверяет размеры и упаковывает
  `[kv_from, length)` через `pack_plane_bf16/v_bf16(..., t0=in.kv_from)`,
  не затирая префикс `[0, kv_from)` (включая строки в тех же 16-key группах).
  `snapshot::bytes`/estimate не изменились.
- `saved_context` (`qwen4_moe_npu_detail.hpp`): добавлены `kv_format` и
  `kv_source` (`hybrid_engine_state::kKvRowsBf16`, `kKvSourceSlot`/`Plane4`);
  `read_context()` заполняет их, `write_context()` проверяет оба слова до
  любых изменений snapshot/rows/df и возвращает `-1` при несовпадении.
- Запись внимания (`attn_block`): после q/k norm + host M-RoPE и округления
  `f2bf` упаковывает именно bf16-строки K (после M-RoPE) и V (без RoPE) в
  plane4 через `pack_plane_bf16`/`pack_plane_v_bf16` на `[P0, P0+T)`;
  упаковка вызывается после `par_for` (не вложена в параллельную область).
  `spec_commit`/`spec_cancel` не менялись: строки за `position()` не читаются,
  повторный forward перезаписывает codes/rms хвоста на тех же позициях.
- Чтение prefill (`T > 8`): ленивый staging только текущего слоя — распаковка
  активного префикса `[0, P0+T)` построчным `par_for` в `p4_stage_k/v` перед
  `attn_dense`/`attn_sparse` (не 10 слоёв сразу).
- Чтение decode/verify (`T = 1..8`): dense-токены распаковывают только
  активный префикс `[0, P0+td)`; sparse-токены собирают объединение `sel`
  в компактный `p4_scratch_k/v` и перенумеровывают позиции: для
  `attn_decode` (T=1) компактные строки идут в порядке `sel`, для `head`
  используется `sel_compact[t]`, для `attn_sparse` переписываются
  `keys[b].pos` через `lower_bound` по общему отсортированному `p4_spos`.
  Для `T > 8` и плотных проходов позиции остаются абсолютными. OpenMP:
  общие `pack_plane_*`/`unpack_plane_*` вызываются только на верхнем уровне
  (запись/snapshots), построчный gather/staging — на кастомном `par_for` и
  общем `unpack_row4`, без вложенных `#pragma omp parallel for`.
- `attn_block` индексирует 10 attention-слоёв через
  `q4m::tq4::kv_layer_idx(il)` (`flm::tq4::kv_layer_idx(il, 4)` = `0..9`);
  GDN-массивы `conv`/`ssm` по-прежнему по сквозному `il`.

### Сборка и статические гейты

- Engine: `FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15` —
  `libqwen4_moe_npu.so` md5 `d99403770be97ac8ef846c1fb661cacb` (2,912,016 B),
  без новых предупреждений в изменённых файлах; `make harness` —
  `q4m_run` собран.
- `src/build`: `ninja -C src/build -j8` — ok.
- `devkit_check.py` — `ok`; `test_devkit_*.py` — 357 тестов OK.
- Временный host-тест адаптера (`/tmp/opencode/test_q4m_tq4.cpp`):
  roundtrip/gather/частичная упаковка `[5,13)+[13,20)==[5,20)`,
  сохранение префикса и grow-copy 32→48, `kv_layer_idx` Qwen4 — PASS
  (в репозиторий не добавлялся).
- Host `q4m_run --logits` q17 (15 токенов): base и plane4 дают один top-1
  (`271`) на последней позиции; prefill `T=15` и `T=14+decode` в plane4
  когерентны (различия в logprob — чувствительность 4-битного кэша/порядок
  суммирования, не NaN/мусор).

### NPU-гейты (официальный пакет `Qwen4-35B-A3B-NPU2`, один инстанс)

Все прогоны: `/dev/accel/accel0` присутствует, до/после `pgrep -af
"flm-real|flm serve"` пуст, `rtp_addresses.lock.txt`/`src/xclbins/` не
изменялись.

- **Память `-c 131072`, свежий сервер** (`qwen4_mem2_plane4` / `qwen4_mem2_base`):
  - base: `VmSize 69787272 kB`, `VmRSS 24302632 kB`, `RssAnon 3695300 kB`;
  - plane4: `VmSize 67841632 kB`, `VmRSS 22357128 kB`, `RssAnon 1749660 kB`;
  - экономия: `VmSize` −1,945,640 kB (1900.0 MiB = 1.855 GiB),
    `VmRSS` −1,945,504 kB, `RssAnon` −1,945,640 kB — ровно ожидаемые
    ~1.86 GiB (10 слоёв KV: 2560 MiB → 660 MiB).
- **Короткие ответы** (reasoning_effort `none`, greedy): base и plane4
  идентичны по md5: `17*23` → `391` (`5a4b25aa…`), BANANA →
  `2 + 2 = 4. / The word is **BANANA**.` (`bd7c7ce2…`), Paris → `Paris`
  (`e20d37a5…`).
- **Длинные промпты** 545 / 1565 / 2765 / 3665 токенов: base и plane4
  ответили `KIWI-7391` (md5 `724f7802…`), без NaN/мусора; >2051 токенов
  (2765/3665) прошли через sparse-indexer (prefill 2048-чанк + второй
  sparse-чанк и sparse decode).
  Логи: `/tmp/opencode/qwen4_p4_gate_server.log`,
  `/tmp/opencode/qwen4_base_gate_server.log`, `qwen4_{p4,base}_gate_*.out.json`.
- **Рост контекста** `-c 512` → `/set r-eff none` → `/set ctx-len 12288`:
  plane4 и base — `391` до и после grow, без ошибок
  (`/tmp/opencode/qwen4_p4_grow2_grow.log`,
  `/tmp/opencode/qwen4_base_grow_grow.log`). Для Qwen4 AutoModel не печатает
  сообщение Qwen3.8 «Context grown…»; rows сохраняются копированием плоскостей
  в `set_max_length()` (проверено отдельным host-тестом).
- **Prefix cache save/resume**:
  - простой end-slot: A1 (692 токена) → B (751) → A2 (723, A1 как префикс):
    plane4 lookup hit, matched 692, prefill 0.536 s vs 2.033 s cold; ответ A2
    (`391`) и md5 совпали с cold и с base
    (`/tmp/opencode/qwen4_p4_pref_{cold,warm}_*`,
    `/tmp/opencode/qwen4_base_pref_{cold,warm}_*`);
  - boundary+end ancestor: P1 (2761) сохранил boundary slot1 (`kv_from=0`,
    1927) и end slot2 (`kv_from=1927`, 2761), затем B (47) вытеснил live;
    P2 (2786) resume slot2 matched 2761/2786, при этом восстановление шло
    через `write_state_kv` boundary + `load_rows([1927,2761))` end с
    сохранением префикса `[0,1927)`; ответ `KIWI-7391` совпал с cold
    (`/tmp/opencode/qwen4_p4kv2_{cold,warm}_*`).
- **Скорость** (`qwen4_speed_short` 42→96 токенов и `qwen4_speed_long`
  3573→96 токенов, greedy):
  | режим | prefill short | decode short | prefill >3.5k | decode sparse >3.5k |
  |---|---:|---:|---:|---:|
  | base | 71.00 tps (0.592 s) | 16.65 tps (5.765 s) | 326.50 tps (10.943 s) | 14.47 tps (6.634 s) |
  | plane4 | 58.29 tps (0.721 s) | 14.94 tps (6.425 s) | 340.89 tps (10.481 s) | 11.93 tps (8.045 s) |
  - накладные расходы gather-декванта: decode −10.3% на коротком контексте,
    −17.6% на sparse >3.5k; prefill в пределах шума/без просадки.
  Логи: `/tmp/opencode/qwen4_{p4,base}_speed_server.log` и
  `qwen4_{p4,base}_speed_qwen4_speed_{short,long}.out.json`.

### Session 18 follow-up (2026-12-17): исправления по Read-Only аудиту `2383114e`

Исправлены 3 находки аудита в `qwen4_moe_forward.cpp`:

- **Освобождение/сжатие staging-буферов.** `state::clear()` и уменьшение
  `max_len` в `set_max_length()` освобождают `p4_stage_k/v`, `p4_scratch_k/v`,
  `p4_spos`, `sel_compact` через `swap` с пустым вектором. В prefill-ветке
  `attn_block` (`T > 8`) dense-токены пасса стейджат только активный префикс
  `[0, P0 + td)`; если в пассе есть sparse-токены (`td < T`), их позиции
  собираются объединением `sel` в компактный `p4_scratch_k/v` (с тем же
  механизмом `p4_spos`/`sel_compact`) вместо распаковки всего `[0, P0 + T)`.
  После prefill-пасса `p4_stage_k/v` освобождаются, если capacity превышает
  `4096 * KVD` элементов (4 MiB на вектор). При длинном sparse prefill
  staging теперь ограничен dense-префиксом (~2051 строка, ~2 MiB на вектор).
- **Переиспользование буферов selections.** `p4_spos` и `sel_compact` перенесены
  в `model::state` и переиспользуют capacity между слоями/токенами. Для `T == 1`
  sparse-позиции `sel[0]` уже отсортированы и без дубликатов: `gather_pos(sel[0])`
  напрямую, без `sort`/`unique`/`lower_bound` и без `sel_compact`.
- **Проверки snapshot в `load_rows()`.** До `put_rows` проверяются размеры
  `in.pos` (`(length - kv_from) * 3`), `in.kc/vc` (`* KVD`), `in.idx_raw`
  (`* IDX_DH`) и `in.idx_pool` (`(length / IDX_POOL - kv_from / IDX_POOL) * IDX_DH`);
  повреждённый snapshot возвращает `-1` до копирования.

Гейты:

- Engine: `FLM_USE_HRX=1 make -j8 CXX=g++-15` — ok, `libqwen4_moe_npu.so`
  2,912,344 B, md5 `ce0e74943c35260748d7497453ab625e`; `src/build` `ninja -j8`
  — up to date; `devkit_check.py` — `ok`.
- Host-тест `/tmp/opencode/test_q4m_fix`: PASS — валидный snapshot грузится,
  короткие `pos`/`kc`/`idx_raw`, длинный `idx_pool` и `kv_from > length`
  отклоняются `-1`, после grow/shrink/reset snapshot снова грузится.
- NPU, plane4 (`FLM_TQ4=1 FLM_TQ4_PLANE4=1`), сервер default ctx:
  - 17*23 → `391` (md5 `5a4b25aa…`), BANANA → `2 + 2 = 4.` /
    `The word is **BANANA**.` (md5 `bd7c7ce2…`);
  - длинный 3665 → `KIWI-7391` (md5 `724f7802…`); после него 17*23 → `391`;
  - `decoding_speed_tps`: short 15.19 tps (prefill 0.711 s, 59.05 tps) против
    14.94 tps в Session 18 (+1.7%); sparse 3573 → 12.44 tps (prefill 12.174 s,
    293.50 tps) против 11.93 tps (+4.3%). Логи:
    `/tmp/opencode/qwen4_fix_p4_*`, `/tmp/opencode/qwen4_fix_measure.log`.
- Память `-c 131072`, `--prefix-slots 0` (чистое состояние движка):
  - plane4 startup: `VmSize 67841632 kB`, `VmRSS 22357316 kB`,
    `RssAnon 1749664 kB` (совпадает с Session 18);
  - после prefill 3665 + 8 decode: `VmSize 71061332 kB`,
    `VmRSS 23693288 kB`, `RssAnon 2521652 kB`;
  - рост `RssAnon` +771,988 kB (~754 MiB) — общий runtime/NPU-рост: base в том же
    прогоне даёт +739,284 kB (3695292 → 4434576 kB); разница plane4/base ~32 MiB,
    256 MiB staging не удерживаются. Логи:
    `/tmp/opencode/qwen4_fix_p4_mem131k_*`, `/tmp/opencode/qwen4_fix_mem_base_compare.log`.
- `flm run -c 512` → `/set ctx-len 12288` → `/set ctx-len 2048` → `/clear`:
  каждый ответ `391`, ошибок нет (`/tmp/opencode/qwen4_fix_grow_clear.log`).

## Session 19 (2026-12-17): AVX-512 `unpack_row4` / `pack_row4` в общем plane4-кодеке

Реализовано AVX-512 SIMD-ускорение построчных кодеков в
`FLM_DLL/include/tq4/tq4_plane4.hpp` с сохранением скалярного эталона и
fallback; формат, RTP, xclbin и флаги не менялись. Один коммит после
зелёных гейтов: `TQ4 common: AVX-512 row codecs for plane4`.

### Изменения

- **`tq4/tq4_plane4.hpp`.** `<immintrin.h>` подключается строго под
  `#if defined(__AVX512F__) && defined(__AVX512BW__)`; скалярные реализации
  сохранены как `pack_row4_scalar<DH>` / `unpack_row4_scalar<DH>` (+
  `*_bf16_scalar`), публичные `pack_row_k4`/`pack_row_v4`/`unpack_row4`
  диспетчеризуют AVX-512 только для `DH = 256` и `DH = 128`, для остальных
  `DH` и без AVX-512 используется скаляр.
  - **Регистровый FWHT.** `DH=256` — 16 ZMM (`__m512`), `DH=128` — 8 ZMM;
    шаги 1/2 внутри ZMM через `_mm512_permute_ps` (0xB1/0x4E), шаги 4/8 через
    `_mm512_shuffle_f32x4` (0xB1/0x4E, cross-128-bit lane), шаги 16/32/64/128
    между регистрами `add/sub` без записи в память; знаковые маски шагов и
    знаки LCG (`apply_signs`) применяются XOR-ом знакового бита (`_mm512_xor_ps`
    при `__AVX512DQ__`, иначе эквивалентный `_mm512_xor_si512`). Для `SEED`
    маски LCG предвычислены constexpr-таблицами, для произвольного seed —
    локальный fallback.
  - **Векторный `unpack_row4`.** 16 центроидов `CB4` загружаются в `__m512
    lut`; нибблы декодируются в 32-битные индексы 0..15 (low nibble — чётный
    dim, high — нечётный) и выбираются `_mm512_permutexvar_ps(idx, lut)` по 16
    элементов; затем регистровый FWHT, `*1/sqrt(DH)`, знаки, `*q_to_rms(rms)`
    и точное bf16 round-to-nearest-even округление целочисленной AVX-512
    арифметикой (`round_bf16_bits`, бит-в-бит с
    `bf16_bits_to_float(float_to_bf16_bits(...))`, без требования BF16 ISA).
    Добавлен `unpack_row4_bf16` — прямая запись raw bf16 bits без float-round
    trip и промежуточного буфера.
  - **Векторный `pack_row4`.** Сумма квадратов: четыре независимых
    `_mm512_fmadd_ps` аккумулятора + `_mm512_reduce_add_ps` (ручной fallback
    для MSVC); RMS/normalize/signs/регистровый FWHT/`*1/sqrt(DH)`;
    квантование по 15 серединам `CB4` через `_mm512_cmp_ps_mask(..., _CMP_GE_OQ)`
    + `_mm512_mask_add_epi32` с tie-to-higher; порог 7 для стандартного CB4
    равен точному скалярному cutoff `-2^-27` (иначе float-расстояния при
    `|x| <= 2^-27` округляются одинаково и `nearest` выбирает 8 чуть ниже
    нуля), пороги проверены на 15/15 границах; упаковка пар нибблов в байты
    через `_mm512_permutex2var_epi32` + `_mm512_cvtepi32_epi8`. Добавлен
    `pack_row_k4_bf16`/`pack_row_v4_bf16` с прямым bf16-входом.
  - **bf16 plane-пути.** `pack_plane_bf16`, `pack_plane_v_bf16`,
    `unpack_plane_bf16`, `unpack_plane_v_bf16` больше не создают промежуточный
    `float vv[DH]` + конверсионный цикл; вызывают bf16-кодеки напрямую.
    `#pragma omp parallel for` обёрнуты в `#ifdef _OPENMP`.
- **`qwen4_moe_npu/qwen4_moe_tq4.hpp`.** `unpack_row_k_bf16` /
  `unpack_row_v_bf16` вызывают общий `unpack_row4_bf16<DH>` напрямую в
  `row + h*DH`, без `float vv[DH]` и второго цикла
  `float_to_bf16_bits` (устранено двойное преобразование float→bf16→bits).
- **`qwen3_8mtp_npu/tools/tq4_plane4_test.cpp`.** Добавлен раздел 10:
  перекрёстный тест AVX-512 vs Scalar для `pack`/`unpack` на геометриях
  `256x4`, `256x2`, `128x2`, `128x4`:
  - pack: 165 f32-векторов на геометрию + 64 bf16-входа (нулевые и
    sub-threshold векторы, отрицательные/чередующиеся/большие конечные
    значения, инверсно-повёрнутые цели на расстоянии `1e-3` от каждой из 15
    середин `CB4`, случайные f32/bf16 разных масштабов, нестандартный seed) —
    коды байт-в-байт совпадают со скаляром, максимальное относительное
    расхождение RMS `3.7e-6` (256) / `1.7e-6` (128), `rms16` отличается не
    более чем на 1 (1 случай из 4 геометрий, сумма переставлена вектором);
  - unpack: 190 случаев на геометрию (паттерны кодов `00/FF/88`,
    инкрементальные/рандомные + RMS `{0,1,512,12345,65535}`) — float и
    bf16-bit выход бит-в-бит со скаляром; проверены 15/15 cutoff-порогов
    `nearest` при tie-to-higher;
  - микробенчмарк ns/row (`/tmp/opencode/s19_final_tq4_plane4_test.log`):
    `256x4` pack `1730.1 → 210.4` (x8.2), unpack `794.8 → 89.2` (x8.9);
    `256x2` pack `1414.7 → 189.4` (x7.5), unpack `732.0 → 84.6` (x8.6);
    `128x2` pack `695.8 → 115.8` (x6.0), unpack `335.4 → 50.6` (x6.6).
    Full-plane (8426x4, 16 threads): pack K/V `24.6/25.4 ms` → `2.1/1.5 ms`,
    unpack `6.3/6.1 ms` → `1.2/1.3 ms`; best of 3 K+V pack `48.4 → 2.9 ms`,
    unpack `9.9 → 2.3 ms`; 1 thread pack `304.2 → 15.5 ms`, unpack
    `49.8 → 6.8 ms` (скалярный baseline — сборка без AVX-512 флагов,
    `/tmp/opencode/tq4_plane4_test_scalar.log`).

### Сборка и статические гейты

- Standalone: `g++ -std=c++17 -fsyntax-only -Wall -Wextra -Wpedantic -I
  flm-dev-kit/FLM_DLL/include` — чисто без флагов и с
  `-mavx512f -mavx512bw`; инстанцирование кодеков для `DH=128/256` также
  компилируется объектным файлом под F+BW.
- Host: `/tmp/opencode/s19_tq4_plane4_test` (AVX-512 flags) — `M2 GATE: PASS
  (all checks)`, лог `/tmp/opencode/s19_final_tq4_plane4_test.log`; сборка
  без AVX-512 флагов также `M2 GATE: PASS` (скалярный fallback, лог
  `/tmp/opencode/tq4_plane4_test_noavx.log`).
- Engine clean builds (`FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15`):
  - `qwen4_moe_npu`: ok, `libqwen4_moe_npu.so` 2,900,088 B, md5
    `2172698e23ca419b606f956c8e2d93c5`
    (`/tmp/opencode/s19_final_qwen4_build.log`);
  - `qwen3_8mtp_npu`: ok, `libqwen3_8mtp_npu.so` 1,883,880 B, md5
    `4d1a83e174a59203030d606d4f9a0464`
    (`/tmp/opencode/s19_final_qwen38_build.log`);
  - новых предупреждений в изменённых файлах нет.
- `devkit_check.py` — `ok` (`/tmp/opencode/s19_devkit_check.log`);
  `test_devkit_*.py` — `628 tests OK` (`/tmp/opencode/s19_test_devkit.log`);
  `git diff --check` чист.

### Живой NPU (`qwen4`, `FLM_TQ4=1 FLM_TQ4_PLANE4=1`, один инстанс)

Пакет `/tmp/opencode/flm_s19_q4`, lib md5
`2172698e23ca419b606f956c8e2d93c5`; все прогоны: `/dev/accel/accel0`
присутствует, после каждого `pgrep -af "flm-real|flm serve"` пуст,
`FLM_Q38_PLANE4_RTP` не задавался, `rtp_addresses.lock.txt`/`src/xclbins/`
не менялись.

- **Финал** (`/tmp/opencode/qwen4_s19_final_measure.log`): сервер default
  ctx 8192, `--pmode performance`; `speed_short` prompt 42 → completion 96:
  decode `14.50 tps` (prefill 0.762 s, 55.10 tps); `speed_long` prompt
  3573 → completion 96: prefill `13.557 s` / `263.55 tps`, sparse decode
  `13.49 tps`; `q17` → `391` (md5 `5a4b25aaed25c2ee1b74de72dc03c14e`),
  `banana` → `2 + 2 = 4.` + `The word is **BANANA**.` (md5
  `bd7c7ce24a83d2d131939825e2c96ca2`), `paris` → `Paris` (md5
  `e20d37a5d7fcc4c35be6fc18a8e71bfa`). Отдельный сервер `--prefix-slots 0`:
  prompt 3665 → `KIWI-7391` (md5 `724f7802ddd2866e3c9a75292d278467`),
  после него `17*23` → `391`, `BANANA` → `The word is **BANANA**.`
- **Повтор** (`/tmp/opencode/qwen4_s19c_final_measure.log`): short decode
  `14.49 tps`, sparse 3573 decode `13.49 tps`, prefill `261.57 tps`
  (13.660 s), `q17` → `391`.
- **Сравнение с Session 18 и same-host контролем.** Хост-нагрузка во время
  замеров плавала (load average 2.4–5.3), поэтому prefill коротких/длинных
  прогонов шумит: в Session 18 follow-up `15.19 / 12.44 tps` и prefill
  `293.50 tps` (в исходной таблице Session 18 — `340.9 tps`). Наш sparse
  decode на финальном lib — `13.49 tps` (ранние прогоны той же реализации —
  до `14.35 tps`), что выше `12.44` и выше same-host старого lib
  `11.66 tps` (`/tmp/opencode/qwen4_s19_old_measure.log`) и `10.41 tps`
  (`/tmp/opencode/qwen4_s19d_old_measure.log`); prefill 3573 на финальном
  lib `261.6–263.6 tps`, а старый lib в том же окне даёт `262.76 tps`
  (ранее — `279.13 tps`), т.е. prefill-разница в пределах шума хоста, при
  этом микробенчмарк и full-plane host-pack/unpack ускорены в 7–20x.
  Короткий decode `14.49–14.50 tps` против `15.19` Session 18 — в пределах
  host-шума (same-host старый lib `15.68 tps` в более раннем окне).

### Живой NPU (`qwen3.8`, smoke)

Пакет `/tmp/opencode/flm_s19_p3`, lib md5
`4d1a83e174a59203030d606d4f9a0464`; лог
`/tmp/opencode/qwen38_s19_final_gate.log`: load line
`attention verify: attention_layer_plane4.xclbin, RTP qk 43008, kv 20768`;
`q17` → `391` (md5 `5a4b25aaed25c2ee1b74de72dc03c14e`), `banana` →
`2 + 2 is 4.` + `BANANA` (md5 `ed1944cda868c1cca98395f85c42c85e`),
`paris` → `Paris` (md5 `e20d37a5d7fcc4c35be6fc18a8e71bfa`); после прогона
процессов `flm-real`/`flm serve` нет.

## Session 20 (2026-12-18): AVX-512 audit polish + permanent `~/flm-tq4`

Commit `TQ4 common: validate plane4 DH and handle non-finite RMS` (code,
test, handoff, results). Format, RTP and kernel artifacts unchanged; no
existing xclbin/RTP was modified.

- **`tq4/tq4_plane4.hpp`.** Added
  `static_assert(DH > 0 && (DH & (DH - 1)) == 0 && DH <= MAX_DIM,
  "plane4 requires power-of-two DH <= MAX_DIM")` to `plane4_layout` and all
  templated `pack_row4*` / `unpack_row4*` codecs (scalar, AVX-512, bf16,
  generic dispatch; 17 sites). `plane4_layout<48, 4>` now fails at compile
  time with the expected message instead of indexing past `wht()`.
- **`tq4/tq4.hpp`.** `rms_to_q16` returns 0 for non-finite (`NaN`/`Inf`) or
  non-positive RMS before `std::lround`; checked NaN, +/-Inf, negative, 0.
- **`tq4_plane4_test.cpp`.** Added scalar fallback test for `DH=32` and
  `DH=64` (36 cases each, f32 + bf16 pack/unpack byte-exact vs explicit
  scalar; `M2 GATE: PASS` both with AVX-512 flags and without).
- **Builds/gates.** Clean `FLM_USE_HRX=1 make -j8 CXX=g++-15`:
  `libqwen3_8mtp_npu.so` md5 `e66d0981855857fa8233be65233df1a6`,
  `libqwen4_moe_npu.so` md5 `b0cb86a833beac222652ba4bd402718d`;
  `devkit_check.py` → `ok`.
- **Cleanup.** Removed `/tmp/opencode/flm_*` sandboxes, three untracked
  `gated_attention_verify/iron/probe_*_aie.py` scripts and `strace.sh`;
  preserved `src/xclbins/Qwen3.8-27B-NPU2/attention_prefill_lq8.xclbin`.
- **Kernel.** With `MLIR_AIE_DIR`/`PEANO_INSTALL_DIR` and
  `/tmp/opencode/xrt/root/usr/bin/xclbinutil`, rebuilt
  `Qwen3_8/gated_attention_prefill_headpar` (`MODEL_TYPE=headpar bitstream`)
  and copied `attn.xclbin` (md5 `dc9acf4fac05c378362f45ccd77c6bd8`, 192,042 B)
  to `src/xclbins/Qwen3.8-27B-NPU2/attention_prefill_headpar.xclbin`.
- **Permanent package `~/flm-tq4`.** `bin/flm` = fresh `src/build/flm`
  (md5 `21cc5a68f35d3956dd1c15771ca897d9`) + `bin/flm-wrapper.sh`; `lib/` =
  fresh `libqwen3_8mtp_npu.so` and `libqwen4_moe_npu.so`;
  `xclbins -> .../src/xclbins`; executable `run-tq4.sh` defaults
  `FLM_TQ4`, `FLM_TQ4_VERIFY`, `FLM_TQ4_PREFILL_BF16`, `FLM_TQ4_PLANE4`
  to 1 and overrides the prebuilt engine libs through `LD_LIBRARY_PATH`.
- **Smoke (`$HOME/flm-tq4/run-tq4.sh`, logs `/tmp/opencode/s20_smoke.log`).**
  - `qwen3.8-mtp:27b` (installed tag for the requested `qwen3.8:27b`):
    load line `attention verify: attention_layer_plane4.xclbin, RTP qk
    43008, kv 20768`; `17*23` → `391` (prompt 27, completion 4).
  - `qwen4:35b-a3b` (installed base for the not-downloaded
    `qwen4-dflash2:35b-a3b`, same fresh `libqwen4_moe_npu.so`): `17*23` →
    `391` (prompt 38, completion 4).
  - No `flm-real`/`flm serve`/`run.exe` processes left. Details:
    `AVX_512_SIMD_AUDIT_ISSUES_FIX_RESULTS.md`.

## Session 21 (2026-12-18): Phase 1A/1B для длинного контекста `qwen3_8mtp_npu`

Commit: `TQ4 qwen3_8mtp: Phase 1A/1B hybrid predicate and ranged KV flush`
(код, `TQ4_HANDOFF.md`, отчёт). Без изменений `.xclbin`, RTP-адресов и
формата `plane4`; `attention_layer_plane4.xclbin` по-прежнему md5
`47dfc31f2f0078a3a0416b282fc0d3ca`, RTP `43008/20768`.

### Изменения

- **Phase 1A, единый предикат.** В `verify/verify_cpu.hpp` вынесена
  `qwen38::uses_hybrid_attn(int attn_ctx)` (env `FLM_Q38_FORCE_HYBRID_ATTN`
  + порог `attn_ctx + ROWS > decode_window()`); `verify_cpu::run()` теперь
  вызывает её вместо локальной копии.
- **Phase 1A, выбор формата кэша.** В `qwen3_8mtp_npu.cpp` в
  `prefill_verify()` и `_verify_window()` вычисляется
  `hybrid = qwen38::uses_hybrid_attn(stack.attention_cache_len())`.
  При `FLM_TQ4=1`: `hybrid` → `to_bf16_attn_caches()` (с понятным
  `std::runtime_error`, если `!plane4() && !prefill_bf16()`, т.к.
  гибридный prefill >32k требует `FLM_TQ4_PREFILL_BF16=1`); иначе прежняя
  логика `verify_tq4() ? to_packed : to_bf16`. В `prefill_verify()` при
  `hybrid` добавлен guard headroom
  `attn_ctx + PREFILL_CHUNK > MAX_L` (аналог `_verify_window()`), чтобы на
  верхней границе `130 816` не выйти за BO.
- **Phase 1B, точечный flush.** В `verify/npu/attn_layer.hpp::append_rows()`
  сохранён `base_row = seen_` до публикации курсора; запись идёт по
  `base_row + r`; вместо полного `cache_.sync_to_device()` для новых `n`
  строк K/V вызываются два `sync_range_to_device_exact()` на
  `(k_at/v_at(base_row))*sizeof(bf16)` длиной `n * DKV * sizeof(bf16)`.
  Полный `cache_.sync_to_device()` при переходе `packed_ → bf16` в
  `to_bf16()` сохранён в обеих ветках (plane4 и non-plane4) — старый
  контекст гарантированно заливается перед точечными доливками.

### Сборка и статические гейты

- `FLM_USE_HRX=1 make clean && FLM_USE_HRX=1 make -j8 CXX=g++-15` — ok;
  `libqwen3_8mtp_npu.so` 1 888 016 B, md5
  `9219dccfbfa2af7db1dc130a04ef6f41` (лог
  `/tmp/opencode/s21_phase1_final_build.log`); новых предупреждений в
  изменённых файлах нет.
- `tq4_plane4_test` (AVX-512 сборка): `M2 GATE: PASS (all checks)` (лог
  `/tmp/opencode/s21_phase1_tq4_plane4_test.log`).
- `devkit_check.py`: `ok` (`/tmp/opencode/s21_phase1_final_devkit_check.log`);
  `test_devkit_*.py`: `628 tests OK` (`/tmp/opencode/s21_phase1_test_devkit.log`);
  `git diff --check` чист.
- Обновлены `~/0.17-tq4/lib/libqwen3_8mtp_npu.so` и зеркало
  `~/flm-tq4/lib/libqwen3_8mtp_npu.so` — md5
  `9219dccfbfa2af7db1dc130a04ef6f41`.

### Живой NPU (`qwen3.8-mtp:27b`, plane4, один инстанс)

Все прогоны: пакет `/tmp/opencode/flm_s21_phase1` (lib md5 `9219dccf…`),
`FLM_TQ4=1 FLM_TQ4_VERIFY=1 FLM_TQ4_PREFILL_BF16=1 FLM_TQ4_PLANE4=1`,
load line `attention verify: attention_layer_plane4.xclbin, RTP qk 43008,
kv 20768`; после каждого сервера `flm-real`/`flm serve` не остаются.

- **Регрессия ≤32k** (`/tmp/opencode/s21_short_gate.log`): `17*23` → `391`
  (md5 `5a4b25aa…`); `BANANA` → `2 + 2 is 4.` + `BANANA`
  (md5 `ed1944cd…`); `Paris` (md5 `e20d37a5…`); exact-512 →
  md5 `0e6395ad974bd16c37d99d242a35ca8d`, prefill `78.58 s / 107.23 tps`,
  decode `3.880 tps`.
- **Принудительный гибрид 17k** (`FLM_Q38_FORCE_HYBRID_ATTN=1`,
  `/tmp/opencode/s21_phase_forced17_short.log`): на точном needle-промпте
  17 000 токенов normal и forced дали идентичный ответ `KIWI-7391`
  (md5 `724f7802ddd2866e3c9a75292d278467`, `completion 8`). На длинной
  генерации (45/49 токенов) оба режима выдали точный секрет и связный
  текст; VmRSS во время decode стабилен (Δ ~11–34 КБ), повторных
  pack/unpack нет.
- **Переход 32 760 → 32 761 и L = 33 000** (`-c 36864`, `--prefix-slots 0`,
  `/tmp/opencode/s21_phase_transition33.log`):
  - prompt `32760`: `completion 50`, ответ начинается с `KIWI-7391` и
    связен (md5 `8a57135f8b5234ac35dd661dd13aa3b0`), prefill
    `369.60 s / 88.64 tps`, decode `89.03 s / 0.562 tps`, verify
    `228.6 ms/row`; первый verify на 32760 идёт non-hybrid и один раз
    пакует кэш, после перехода через 32761 — один раз `to_bf16`, дальше
    гибрид без пинг-понга.
  - prompt `33000`: тот же точный ответ (md5 совпал), prefill
    `372.29 s / 88.64 tps`, decode `88.92 s / 0.562 tps`, verify
    `234.0 ms/row`, kv `33049/36864`.
  - Память: decode VmRSS Δ `25.8 КБ` (32760) и `2.3 КБ` (33000); VmSize
    после короткого прогрева (~20 с, HRX retains mappings) выходит на
    плато `49.03 ГБ` / `50.79 ГБ` и далее не растёт — BO churn/утечек нет.
- **L = 65 000 при `-c 65536`** (`/tmp/opencode/s21_phase_long65.log`):
  `completion 47`, точный связный ответ `KIWI-7391 + 2 предложения`
  (md5 `4cac012e2776431a46180c5a33ff1e09`), prefill
  `818.64 s / 79.40 tps`, decode `98.65 s / 0.476 tps`, verify
  `290.7 ms/row`, kv `65046/65536`; VmRSS decode Δ `21.1 МБ`, VmSize
  после прогрева на плато ~`51.6 ГБ`; OOM/NaN нет.
- **L = 98 000 при `-c 100000`** (`/tmp/opencode/s21_phase_long100.log`):
  `completion 47`, тот же точный связный ответ (md5
  `4cac012e2776431a46180c5a33ff1e09`), prefill
  `1406.97 s / 69.65 tps` (~23.5 мин), decode `118.32 s / 0.397 tps`,
  verify `329.0 ms/row`, kv `98046/100000`; VmRSS во время decode
  стабилен (старт `17.22 ГБ` → финиш `16.96 ГБ`, колебания в пределах
  ±0.3 ГБ), VmSize после прогрева ~`53.4 ГБ`; OOM/NaN/ошибок нет.
- Детали и полные логи: `QWEN38_PHASE_1A_PHASE_1B_REPORT.md`,
  `/tmp/opencode/s21_phase_*.log`, `/tmp/opencode/s21_p1_*.mem.json`.
