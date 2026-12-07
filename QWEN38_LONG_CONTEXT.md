<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen3.8-27B-MTP: long context (130k) on FastFlowLM / NPU2

Status report and operating notes. Everything below was measured on the reference
host (AMD NPU2, `aie2p`, 8 columns, 64 GB RAM, `ulimit -l` 48 GiB) with
FastFlowLM 1.0.15 and the HRX portable runtime.

## 1. What was achieved

| | Stock engine | Patched engine |
|---|---|---|
| Max context | 16 377 tokens | **130 816 tokens** |
| Buffer (KV rows) | 16 384 | 130 944 (1023 prefill blocks) |
| Decode above 16k | none (verify replay is 16k-bounded) | hybrid verifier |
| Speculation above 16k | MTP head off | host lookup drafter and/or DFlash2 |
| 100k document, 2nd question | full prefill again | prefix-cache resume |

The stock cap comes from the verify attention replay: its KV chunk count is a
10-bit BD field, i.e. at most 1023 chunks of 16 rows = 16 368 rows. The prefill
attention core uses 128-row blocks, so the cache itself can be 1023 x 128 =
130 944 rows; the last 128 rows are the padding/headroom, hence 130 816 usable.

### Important off-by-one fixed

The BD size field is 10 bits and is written **directly** (`dim_size_mask = 0x3FF`),
so 1024 does **not** fit: it wraps to zero and the attention streams the wrong
history silently. Both the host guard and the verify assert used to allow 1024.
`-c 131072` was the only mode that reached `131072 / 128 = 1024` blocks, and it
produced wrong-language / hallucinated answers. The cap is now 1023.

## 2. Commits

| Commit | What |
|---|---|
| `78108489` | 130k context cap, prefill-core long-context decode, host lookup drafter |
| `724268b3` | hybrid verifier (48 delta layers on their fused bitstream, 16 attention layers on the prefill core) |
| `3a285235` | 1023-block boundary fix, replay cap 16 368, hard guards at 1024 |
| `5db71300` | delta q4: drop the dead `b_col` cache (+6.4% decode); L=16 mmul tiling groundwork |

Build:

```bash
cd flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu
make FLM_USE_HRX=1 CXX=g++ -j16
```

Artifact (host-specific: GLIBC 2.38 / GLIBCXX 3.4.32; do not redistribute):

```
/home/opencode/patched/libqwen3_8mtp_npu.so
sha256 f016991e7e23f3447429605075e0c9ed16837adb272fc62cee509a56d31aafcc
```

Install (on the host, `/opt/fastflowlm` is read-only inside the sandbox):

```bash
sudo cp /opt/fastflowlm/lib/libqwen3_8mtp_npu.so \
        /opt/fastflowlm/lib/libqwen3_8mtp_npu.so.stock-1.0.15
sudo cp /home/opencode/patched/libqwen3_8mtp_npu.so \
        /opt/fastflowlm/lib/libqwen3_8mtp_npu.so
```

## 3. Architecture changes

### 3.1 Cache geometry (`verify/npu/attn_weights.hpp`)

- `CHUNKS_LIMIT = 1 << 10` names the 10-bit field width; the **count cap is 1023**.
- `PREFILL_BLOCKS_LIMIT = 1023`.
- `max_context() = 1023 * 128 = 130944`.
- `replay_context() = 1023 * 16 = 16368`.
- `attn_layout::build()` accepts `max_len <= 130944` and requires a multiple of
  `PREFILL_CHUNK` (128).
- `gen_prefill_attn_seq()` throws if a round would broadcast more than 1023
  blocks; `gen_attn_layer_seq()` throws at 1024 replay chunks.

### 3.2 Engine (`qwen3_8mtp_npu.cpp`)

- `_usable_context() = 130944 - 128 = 130816`.
- `_kv_buffer_rows()` clamps to 130944.
- `forward()` uses the verify module for every decode; `verify_cpu::run()` decides
  per pass whether to substitute the prefill attention core.
- The MTP head is built only while the buffer is <= 16 384 rows (its own layout
  cap); its real contexts stay <= 16 256, so it never reaches 1024 chunks.
  Above that the host lookup drafter takes over.

### 3.3 Hybrid verifier (`verify/verify_cpu.hpp`)

`verify_cpu::run()` inspects `stack_->attention_cache_len()`:

- `ctx + 8 <= replay_context()`: the 16 full-attention layers use the fused
  `attention_layer.xclbin` (fast, 8-row bitstream);
- above: they use `prefill_attn_block` (128-row kv blocks, reaches 130k).

The 48 delta-net layers always stay on `deltanet_layer.xclbin`; they are
context-free and are 75% of the verify-path weight stream. `long_context_attn()`
lets `forward()`, `_verify_window()` and the speculation path cross the replay
cap.

Measured verify-pass split at 4k (`DECODE_PROFILE=1`): delta 1383 ms (75%),
attention 368 ms (20%), lm_head 66 ms, host 19 ms.

### 3.4 Host lookup drafter

Above 16k the MTP head is absent. `lookup_draft()` finds the most recent earlier
occurrence of the last 4-8 committed tokens and proposes up to 7 continuations;
`prefill_verify()` (hybrid) checks the batch. Output is exact as long as the
batch and single-row paths agree numerically.

### 3.5 Prefix cache (no code change needed)

`modeling_qwen3_8mtp.cpp` sets `prefix_cache_.boundary_only = true`, so only the
**boundary slot** (everything before the first user turn) is saved. That is
enough if the reference document lives in the **system** message: the boundary
slot then contains the document and is shared by every request.

## 4. Measurements

### 4.1 Decode speed

| Scenario | Before | After |
|---|---|---|
| 4k context, verify decode | 0.70 t/s | unchanged |
| 4k context, MTP | 6.2-6.4 t/s | unchanged |
| 17k, prefill-core decode (before hybrid) | 0.26-0.31 t/s | - |
| 17k, hybrid plain/free-form | - | **0.61 t/s** |
| 17k, hybrid + lookup, copy task | - | **3.74 t/s** |
| 17k, hybrid + DFlash2, code review | 0.58 t/s | **1.64 t/s** (2.8x, accept 2.54) |
| 17k, hybrid + DFlash2, code review, 128 tok | - | **2.10 t/s** (accept 3.38, hit 49.2%) |
| 17k, combined lookup+DFlash2, copy code | - | **4.43 t/s** (accept 6.62, hit 94.6%) |
| 17k, combined lookup+DFlash2, free-form review | - | 2.12 t/s (accept 3.38; falls back to DFlash2) |

DFlash2 profile at 17k, 128 tokens (`FLM_DFLASH_PROF=1`, per draft cycle):

```
absorb 29.0 ms | layers NPU 188.8 ms | layers host 104.1 ms | lm_head 33.5 ms | selector 2.1 ms | ctx rows 2047
```

The drafter is ~0.36 s of a ~2.1 s cycle; the hybrid verify is the other ~1.7 s. The 2048-token
window is saturated at 17k (`ctx rows 2047`), so raising it would not add rows; the next
decode win is the verify kernel (decode-shaped attention/GEMM), not DFlash2 tuning.

Key finding: the prefill GEMM's 512-row tile costs ~3.1 s regardless of L, so
single-token decode through the whole prefill module was the bottleneck, not the
context. The hybrid pays that cost only for the 16 attention layers; speculation
amortizes it over several verified tokens.

### 4.2 Prefix cache

Document in `system`, question in `user`, `qwen3.8-mtp:27b`, `-c 131072`.

| Document | First request (prefill) | Second question (prefill) | Slot |
|---|---|---|---|
| 17 097 tok | 177.54 s | **3.94 s** | 1552 MiB |
| 100 196 tok | 1398 s (~23.3 min) | **5.03 s** | 8369 MiB |

### 4.3 Real 100k code-review cycle (DFlash2 + prefix cache)

Document ~98k tokens in `system` (Python function at the end), two different review
questions in `user`, `qwen3.8-dflash2:27b`, 128 max tokens.

| | wall | prefill | decode | decode t/s | DFlash accept |
|---|---|---|---|---|---|
| A: first review (cold) | 1434 s (~23.9 min) | 1326.63 s | 104.81 s | 1.22 | 2.74 |
| B: follow-up fix (warm) | **54 s** | **4.91 s** (98 350 cached) | 44.71 s | **1.97** | 3.39 |

Slot: **8219 MiB** for 98 350 tokens; budget 14336 MiB. Both answers were correct
and concise (empty-list bug; then a guard-based fix). So the working loop is:
one ~22-minute document ingestion, then ~1 minute per follow-up question at 100k.

### 4.4 Where the warm cycle goes

A warm 100k cycle (~2.1-2.2 s) decomposes as:

| part | cost |
|---|---|
| 48 delta-net layers (fused verify bitstream, L=8) | ~1.38 s (75%) |
| 16 attention layers (hybrid prefill core, KV stream) | ~0.3-0.5 s (~20%) |
| lm_head_8 | ~0.07 s |
| DFlash2 drafter (absorb + 5 layers + selector) | ~0.36 s (~17%) |

The delta weight stream (~75% of ~15.4 GB) is the floor and is **shared across the
8 verified rows**, so the multiplier is the acceptance length: 3.4/7 accepted gives
~4.4 tokens per cycle; 5.5/7 would give ~0.33 s/token (~1.5x). The attention shape
is only ~20% of the cycle, so a decode-shaped attention kernel is a smaller lever
than it looks; weight bandwidth and acceptance are the real ones.

Slot cost ~84 KiB/token + 151 MiB state:
- 17k -> ~1.55 GiB
- 100k -> ~8.2 GiB
- 131k -> ~10.8 GiB

Memory at 100k: live KV ~6.25 GiB + slot ~8.2 GiB + weights ~17 GB + state ~0.16 GB
~= 32 GB. Fits 64 GB; the slot is host RAM, not a pinned BO.

### 4.5 Delta kernel: the dead `b_col` cache (+6.4%)

The default q4 mmul path takes its per-group activation sums from the matrix
unit and never reads `b_col_reduce_*`; only the `Q4K_MAC_LEGACY` vector x scalar
kernel does. `proj_main` nevertheless filled that 17 KiB cache at `i == 0` for
every mvm, and `proj_tile` allocated it on every projection core. Both the fill
and the allocation are now behind `Q4K_MAC_LEGACY` (default 0), which still
builds the old kernel with `make bitstream Q4K_MAC_LEGACY=1`.

A/B on the 433-token ITEM list, 4096 ctx, MTP, HRX, same request:

| xclbin | 32 tokens | 128 tokens | accept | output |
|---|---|---|---|---|
| shipped | 6.577 t/s (4.87 s) | 7.644 t/s (16.75 s) | 5.20 / 6.47 | reference |
| rebuilt | **7.005 t/s (4.57 s)** | **8.134 t/s (15.74 s)** | 5.20 / 6.47 | identical |

+6.4-6.5% on both lengths; the acceptance and the text do not move. The host
harness (`make host`) stays at ~23-24 ms for 8 rows, so this is steady-state
dispatch work, not the one-pass latency the harness includes.

This build: `build/QWEN3_8_27B/xclbins/deltanet_layer.xclbin`, 305 770 B,
sha256 `21245c0e6ca6ff233ee0e7192b3ac36d78e341fecf95d966cd258a7e2ff15d90`,
`rtp_addresses.txt` empty. Install by backing up and replacing
`/opt/fastflowlm/xclbins/Qwen3.8-27B-NPU2/deltanet_layer.xclbin`; no engine
rebuild and no RTP coupling.

### 4.6 L=16 status: q4 compiles, the layer does not fit

The q4 tiling is generalized to `L = 8/16`: two 8-token halves share one weight
tile, each half keeps the L=8 register set, and `proj_main.o` compiles at
`L_TOKENS=16`. The full bitstream is still blocked by two hard limits, both
measured from the target model/layout:

1. **rms hidden residency.** 16 rows x D bf16 need 16 CT memory banks. The rms
   core reaches own + west + north + south, but own 4 banks are `x_ping`,
   `x_pong`, `w`, `y`; west/north/south give at most 3 x 4 = 12. With the
   current tile it has only 2 reachable neighbour tiles = 8 rows, which is the
   `rms_residual.py` capacity check. The C ABI also spells out `h0..h7`
   (`static_assert(L_TOKENS == 8)`).
2. **x replay memtile.** The dedicated down buffer is
   `L_TOKENS * intermediate_size` bf16 = 544 KiB at L=16, over the 512 KiB
   (`0x80000`) memtile. At L=8 it is 272 KiB; the shared qkv/o/up_gate buffer
   is 160 KiB at L=16 (96 KiB at L=8).

So a 16-row block needs an rms redesign (DDR/memtile-backed `h`, or a
different phase schedule) and a split down phase -- a dataflow project, not a
knob. The largest block that fits both limits without that redesign is 12:
down 408 KiB, and 12 resident rows via moving rms to `CT[1][3]` and swapping
`gate` out of `CT[2][3]` (west/north/south = 12). That still needs q4 8+4
tiling and engine support for 11 drafts.

### 4.7 Weight prefetch depth: negative

Four weight stages per CT (18.9 KiB, crossing a 16 KiB bank) measured 34 ms
against 24 ms for ping/pong in the host harness. Deeper prefetch is worse on
this array; reverted.

### 4.8 L=12/16 acceptance probe: the drafter is the limit

The verified block can already be widened on the host: `verify_cpu::run` tiles
any `L` into `L_TOKENS` windows and uses the host lm_head above eight rows, so
an L=16 verify is numerically the target pass a future L=16 kernel would run
(only slower, two L=8 dispatches per layer). Forcing the same host head at
L=8 gave the same 6.71/7 as the device head, so the projection backend is not
the variable.

MTP head, 433-token ITEM prompt, 4096 ctx, 128 generated:

| block | acceptance | decode | note |
|---|---|---|---|
| L=8 (k=7) | **6.71 / 7** | 8.07 t/s | production head, default |
| L=12 (k=11) | 5.79 / 11 | 1.31 t/s | invalid as a true 12-block, see below |
| L=16 (k=15) | 5.45 / 15 | 1.15 t/s | invalid as a true 16-block, see below |

The k=11/15 rows are **not** a larger-block acceptance result. The MTP head is
built for seven steps; running it past that degrades its cache/mask and pulls
the mean down. The first cycle proves it: with `max_tokens=4`, both k=7 and
k=15 accept exactly **5.00** -- the extra eight drafts are not accepted, and the
first seven drafts are the same. So the useful reading is "the extra slots do
not pay on this prompt", not "L=16 is slower".

Free-form is worse than the copy list. An 81-token Python-review prompt,
64 generated, 4096 ctx:

| drafter | acceptance | decode |
|---|---|---|
| MTP head (k=7) | 2.61 / 7 | 3.81 t/s |
| DFlash2 (k=7) | **4.15 / 7** | **4.79 t/s** |

So the earlier 5.2/7 MTP figure was task-dependent; on free-form code review
the MTP head is **below** DFlash2. A crude independent-draft model from 4.15/7
(per-slot survival ~0.87) puts a hypothetical 15-slot block at ~5.7 accepted:
about 15% less delta time, ~10% end to end -- not the 2x the block size
suggests. L=12 is the cheaper version of the same estimate.

Conclusion: the delta kernel is already amortized over eight rows, and the
free-form limit is **draft quality**, not block width. L=16 needs the rms/memtile
redesign and a 15-step drafter; L=12 needs a tile swap and q4 8+4. Neither is
justified by this measurement. If a larger block is still wanted, do L=12
first; otherwise the measured wins are the 6.4% `b_col` removal and DFlash2.

The probe also exposed a real latent bug: `npu_delta_layer::can_commit_prefix()`
returned true unconditionally, but a tiled window (`L > L_TOKENS`) leaves
`last_window_ = -1` and `commit_prefix()` then throws. It now reports
`last_window_ >= 0`; L=8 is unchanged, L>8 takes the correct rollback +
re-prefill path.

### 4.9 DFlash2 selector top_k: 8 beats the package's 16

The selector is a host-side path over the DFlash2 logits; the target verifier
still decides every committed token, so this changes acceptance and speed, not
the output. The package config ships `selector_top_k = 16`. Two free-form code
prompts, 128 generated, 4096 ctx:

| prompt | top_k=8 | top_k=16 |
|---|---|---|
| `process()` review | **3.23 / 7**, 4.16 t/s | 3.10 / 7, 4.01 t/s |
| `merge()` review | **4.04 / 7**, 4.87 t/s | 3.70 / 7, 4.54 t/s |

The 64-token run agreed (4.25 vs 4.15; 5.21 vs 4.79 t/s), and top_k=32/64 were
worse (3.85/7). Set `FLM_DFLASH_SELECTOR_TOPK=8` (new env override in
`dflash2_draft.hpp`) or edit `selector_top_k` in the package config. The output
text is identical.

Lookup `min_m` (4/6/8) made no difference: the ITEM copy is already **6.94/7 at
100% hit**, and the code-copy prompt is DFlash2-bound. Keep 6.

### 4.10 TurboQuant: where it fits, and why it is not a quality lever

TurboQuant (arXiv 2504.19874) rotates each K/V vector (random or Hadamard),
applies a per-coordinate Lloyd-Max codebook, and uses a 1-bit QJL residual for
unbiased inner products. The paper reports quality-neutral 3.5-bit and marginal
2.5-bit; 4-bit is the safe operating point. The cliff is model-specific:
independent MLX tests show Qwen3-1.7B at 3-bit dropping to logit cosine 0.128,
while 4-bit holds 0.949; vLLM's 3-bit preset carries +20.6% PPL against +2.7%
for 4-bit. For a quality-first 27B model, 4-bit (or 3.5-bit with a gate) is the
target; 3-bit is not.

It applies to the 16 full-attention layers' KV cache (bf16 today,
`2 * MAX_L * DK` per layer), the host prefix-cache slot, and the DFlash2
drafter's 2048-row host KV -- **not** to the delta-net recurrence, which is a
matrix state rather than a KV cache. The attention share is ~20% of the warm
cycle, so the decode gain is bounded: a 4x KV bandwidth cut is a ~5-10%
end-to-end win, not the delta stream's 75%. The memory wins are real: live KV
6.25 GiB -> ~1.7 GiB at 4-bit, prefix slot 8.2 GiB -> ~2.2 GiB.

The kernel cost is the reason to wait: the AIE attention kernels read bf16 K/V
from DDR and do the score/AV math; TurboQuant needs the rotation (WHT),
codebook indices and dequant/QJL in that path, plus a new KV layout and replay
BDs. First run a **host-side quality simulation** on the CPU attention block at
4-bit/3.5-bit over a 17k document and compare logits/cos; only then consider the
AIE kernel. Until that passes, keep bf16 KV -- and take the selector top_k=8
win, which changes no numerics at all.

### 4.11 TurboQuant host probe on the real 27B KV cache

`FLM_TQ_SIM_BITS=3|4` quantizes each K/V head vector in place after it is
written (WHT + Lloyd-Max MSE codebook, inverse, bf16), so the target attention
runs on the real cache with the reconstruction error a compressed cache would
have. It is the MSE variant; the QJL residual is not simulated, so its
inner-product error is slightly pessimistic. The AIE kernel is untouched --
the host overhead in the numbers below is the probe, not the kernel cost.

17,118-token code review (`c_review128`, 32k ctx, DFlash2 top_k=8, 128 tok):

| cache | prefill | decode | t/s | accept | answer |
|---|---|---|---|---|---|
| bf16 | 168.5 s | 53.3 s | 2.40 | 3.70 / 7 | empty-list bug |
| 4-bit | 196.0 s | 60.6 s | 2.11 | 3.23 / 7 | same prefix |
| 3-bit | 195.9 s | 60.6 s | 2.11 | 3.23 / 7 | same prefix |

17,095-token secret-code retrieval (`longreq`, 7 tok): bf16, 4-bit and 3-bit
all answer **483921**; accept 1.33 in all three.

The real 100k gate also passes. `cr100` (98 381-token document, 128 / 86
tokens, DFlash2 top_k=8, prefix cache 14 GiB / 1 slot):

| run | prefill | decode | t/s | accept | answer |
|---|---|---|---|---|---|
| bf16 cold | 1326.6 s | 104.8 s | 1.221 | 2.74 | empty-list bug |
| 4-bit cold | 1456.6 s | 102.9 s | 1.244 | 2.85 | same diagnosis |
| bf16 warm | 4.91 s | 44.7 s | 1.968 | 3.39 | guard fix |
| 4-bit warm | 5.04 s | **37.2 s** | **2.313** | 3.63 | same fix |

The 4-bit cold answer identifies the same `IndexError` (it names `n//2 - 1`
rather than `n//2`; both are empty-list failures) and the warm answer builds
the same median with the guard moved before `sorted`. Prefix cache works:
98 350 of 98 376 tokens resumed from slot 1, 8 219 MiB.

The clean control is the missing row: same engine, same bcol xclbin,
`selector_top_k=8`, TQ off. Cold 1353.1 s / 103.0 s / 1.242 t/s, accept 2.85;
warm 5.00 s / **39.8 s / 2.212 t/s**, accept 3.60. So **bcol + top_k=8
deliver +12.4% warm** (1.968 -> 2.212 t/s) with the same answer. The 4-bit
probe's 2.313 is **not** a TurboQuant speed win: it carries the same bcol+top8,
the host probe only adds work, and its accept (3.63) is 3.60 within noise.

So the 27B tolerates 4-bit at 100k, and the 3-bit cliff seen on Qwen3-1.7B
(head_dim 64/128) does not appear at head_dim 256. The production gain is
bcol + top_k=8, not the probe. The AIE rotation/LUT kernel is justified only
if memory or prefix-slot pressure becomes real (slot 8.2 -> ~2.2 GiB); at
64 GB that is not the current constraint. Keep the 4-bit probe as a validated
option, and keep 3-bit behind its own 100k gate.

### 4.12 Long-context drafter: the model tag is the A/B

At `-c 131072` the engine logs
`context ... exceeds the MTP head's 16384-row layout cap -- MTP head off,
long-context lookup drafter enabled`, but the frontend still prints
`Speculative decoding enabled (MTP draft head)` and the old stats line labeled
every non-DFlash run `MTP`. So an 8k prompt on `qwen3.8-mtp:27b` with a 130k
context is **lookup**, not MTP: the reported `2.04 / 2.37` acceptance is the
lookup drafter over the few suffix matches, and the `1435 / 1011 declined` are
**lookup misses**. `FLM_DFLASH_SELECTOR_TOPK` is a DFlash2 knob and does
nothing in that run.

The same 8,385-token summary prompt, 256 generated, 32k context:

| request model | drafter | decode | t/s | accept | declines |
|---|---|---|---|---|---|
| `qwen3.8-mtp:27b` | lookup (MTP off) | 229.3 s | 1.12 | 0.50 | **251** |
| `qwen3.8-dflash2:27b` | DFlash2 top_k=8 | **117.9 s** | **2.17** | 1.80 | 0 |

That is 2x on the same prompt, and the DFlash2 run has no lookup-miss cascade.
The 1.80 acceptance is low for this repetitive summary; the code prompts were
4.15/7. Rule: the **request body model and the server model must both be
`qwen3.8-dflash2:27b`** for long-context free-form; the MTP head only exists
under its 16k layout cap (the engine adds ~4k of context headroom, so
practically <=12k).

The diagnostic engine now:
- labels a null `spec_mod`/`df` run `lookup`, not `MTP`;
- prints `lookup_miss`, `head_ahead`, `no_hist`, `draft_short` etc. counters;
- realigns the MTP head (`crop(C-1)`) when it is ahead of the base, and crops
  after a post-draft short return, instead of declining for the rest of the
  turn.

### 4.13 TurboQuant upside: the attention stage is KV-stream-bound (2026-12-07)

4.10 priced a 4x KV cut at "5-10% end to end" because it puts attention at ~20%
of the warm cycle. The 100k map and the row-bound A/B say otherwise:

- 100k warm, `PREFILL_PROFILE=1`, hybrid at L=8: `attn:gate` is 84.1 ms/layer and
  the attention stage is 2154 ms of the 2679 ms pass.
- It is device time: 16.8 device / 0.9 host ms/layer at 17k, ~98% device at
  100k (`ab100_hp_server.log`).
- Row-bound (`L_valid`) saved only 16.66 -> 16.21 ms/layer (-1.4%). The skipped
  CTs still drain the KV locks, so that saving is the q-row compute alone:
  **~1-2% of the stage. ~99% is the key stream pacing the round.**
- 17k -> 100k is 16.7 -> 84.1 ms/layer, 5.0x for 5.8x keys: linear in KV bytes.

So a 4x smaller KV row targets the dominant term, not 20% of it: at 100k
`attn:gate` 1345 ms could fall toward ~350-500 ms even after the LUT dequant,
i.e. the pass 2679 -> ~1700-1900 ms and 2.19 -> ~3.0-3.4 t/s. The kernel must
keep the compact row inside the memtile->CT broadcast and dequant per CT;
dequantising into the shared path first would put the bytes back.

Quality is already gated (4.11). What is left is the kernel: WHT + Lloyd-Max
LUT on the KV write, dequant/QJL in the score/AV path, a compact KV layout and
the replay BDs.

## 5. Operating recipe

```bash
flm serve qwen3.8-dflash2:27b -c 131072 \
  --prefix-cache-mb 14336 --prefix-slots 1
```

Request shape:

```json
"messages": [
  {"role": "system", "content": "REFERENCE DOCUMENT. ...\n\n<entire document>"},
  {"role": "user",   "content": "<question>"}
]
```

- The document must be **before the first user turn** (system is the natural place)
  for the boundary slot to cover it.
- DFlash2 (`qwen3.8-dflash2:27b`) is the default for free-form code review; the
  base `qwen3.8-mtp:27b` is fine for copy-heavy work via lookup.
- `stream: true` for long answers: the client timeout then only has to cover
  inter-token gaps, not the whole reply.
- Cold start at 100k is ~23 min (the first request pays the full prefill). Warm
  it once, or raise the client timeout for the first request.
- `FLM_DISABLE_SPECULATION=1` gives plain decode for A/B and reproducibility.
- `FLM_Q38_DECODE_VIA_PREFILL=1` forces the old whole-stack prefill decode (A/B).

## 6. Known limitations

- Above 16k the MTP head is not used; speculation is the host lookup drafter or
  DFlash2. DFlash2's own sliding window is 2048 and works at any context. A
  `qwen3.8-mtp:27b` request at 130k therefore runs **lookup**, not MTP: use
  `qwen3.8-dflash2:27b` in both the server and the request body. The old stats
  line called every non-DFlash run "MTP"; the diagnostic engine labels it
  `lookup` and reports `lookup_miss` (4.12).
- Speculative batches and single-row decode use different tile shapes; a bf16
  near-tie can flip a token, so the output is not always bit-identical to plain
  decode. Quality/coherence are unaffected; use `FLM_DISABLE_SPECULATION=1` when
  exact reproducibility matters.
- The prefix cache lives in process RAM; a server restart loses it. It helps
  separate requests that share a system-prefix, not a client that resends the
  document inside the user message.
- 100k prefill is inherently ~20-23 min (attention is O(L * context) and the
  weight stream is the rest). The prefix cache is what makes it a one-time cost.
- The patched library is built for this host's glibc/libstdc++; it is not a
  redistributable artifact.

## 7. Remaining opportunities (no kernel redesign)

Given the 4.4 breakdown, the useful host-side levers are about **acceptance** (the
delta weight stream is fixed), not about the verify shape:

1. DFlash2 for all long-context free-form work (done).
2. Prefix cache with the document in `system` (done; recipe above).
3. Combined drafter: try the free prompt lookup first and fall back to DFlash2 when
   it does not produce a full block. **Done**: copy-the-function 4.43 t/s / accept
   6.62 vs ~2.1 for DFlash2 alone; free-form review unchanged at 2.12 t/s.
4. DFlash2 window A/B: `sliding_window` is 2048 (already saturated at 17k). A larger
   window is a config-only change (the drafter attention is host). **Tested**:
   4096 gives accept 3.23 / 1.95 t/s against 3.38 / 2.12 at 2048 -- worse, because
   the model was trained with 2048. Keep 2048.
5. MTP head with a sliding window: the 5.2/7 figure was the copy task, not
   free-form. On the Python-review prompt the MTP head is 2.61/7 against
   DFlash2's 4.15/7 (4.8), so windowing it is not a clear win; keep DFlash2 for
   free-form and the lookup drafter for copy.
6. Context-reset cost and prefill/chunk/tuning knobs (small).

## 8. Kernel-level work (not done)

- **Weight bandwidth / lower-bit weights for the delta layers** (75% of the cycle,
  ~11.5 GB streamed per verified block). A better DMA schedule or a 3-bit format
  would move the floor; quality and layout work required. Removing the dead
  `b_col` work already recovered 6.4% (4.5); deeper prefetch did not (4.7).
- **Larger verified block** (16 rows instead of 8): the q4 tiling is ready and
  compiles, but the full layer does not fit: rms `h` needs 16 banks against 12
  reachable, and down's x replay is 544 KiB against a 512 KiB memtile (4.6).
  12 rows is the largest block that fits both; it needs a tile reshuffle, q4
  8+4 tiling and an 11-draft engine path. The acceptance probe (4.8) does not
  justify it on free-form: extra slots barely pay when the drafter accepts
  ~4/7, and the MTP head is 7-step-limited. Do L=12 first if this is revisited.
- **Decode-shaped attention/GEMM** (M = 8/32 instead of 128 query rows): helps the
  ~20% attention share, not the delta stream; lower ROI than it first looked.
- KV compression: 4-bit TurboQuant is the safe target (3-bit is model-specific
  and can destroy Qwen3-class logits; 3.5-bit needs a gate), and it only buys
  the ~20% attention share. Do a host quality simulation before the AIE
  rotation/LUT kernel work (4.10). Not a quality lever -- it is a memory and
  bandwidth one.
- Q8_0 weights for Qwen3.6-MoE: the engine already has Q8_0 hooks (lm_head,
  weight descriptor); use a Q8_0/BF16 GGUF source and prefer partial Q8_0
  (attention + shared expert + lm_head) over a full 35B Q8_0 (~38 GB weights).

## 10. Approved next plan

- [x] Combined drafter: lookup (>=6-token suffix, full 7-token continuation) then
      DFlash2. Copy 4.43 t/s / accept 6.62; free-form unchanged at 2.12 t/s.
- [x] DFlash2 window A/B: 4096 is worse than 2048; keep 2048.
- [x] MTP head with a sliding window: rejected for free-form. The 5.2/7 figure
      was the copy task; on the Python-review prompt MTP is 2.61/7 against
      DFlash2's 4.15/7 (4.8). Keep DFlash2 for free-form.
- [x] Delta q4: remove the dead `b_col` fill/allocation. +6.4% decode at both
      32 and 128 tokens, same output and acceptance (4.5).
- [x] DFlash2 selector top_k=8: +4-7% free-form t/s on two prompts, output
      identical (4.9). Env `FLM_DFLASH_SELECTOR_TOPK=8`.
- [x] L=12/16 acceptance probe (4.8): the extra slots do not pay on free-form.
      MTP is 2.61/7 vs DFlash2 4.15/7; the MTP head is also 7-step-limited, so
      the naive k=11/15 numbers are invalid. No larger block for now.
- [ ] L=16 verified block (deferred): q4 tiling compiles, but the layer is
      blocked by rms residency (12 reachable banks) and down's 544 KiB >
      512 KiB memtile (4.6). L=12 is the cheaper form if this is revisited.
- [x] TurboQuant 4-bit host probe: 17k code review, 17k secret-code retrieval
      and the real 100k review all survive; probe is `FLM_TQ_SIM_BITS=3|4`
      (4.11).
- [x] Clean 100k A/B: bcol + selector top_k=8 give **1.968 -> 2.212 t/s warm**
      (+12.4%) with the same answer; the 4-bit probe's 2.313 is not a TQ speed
      win (same bcol+top8, host probe overhead, accept 3.63 vs 3.60).
- [x] Install artifacts staged in `/home/opencode/patched/`:
      `deltanet_layer.xclbin` (bcol, sha256 21245c0e...) and
      `libqwen3_8mtp_npu.so` (top_k env + can_commit_prefix + decline
      diagnostics, sha256 d5f17d06...), with `install_bcol_top8.sh`.
- [x] Decline/model-tag diagnosis (4.12): at 130k the MTP head is off and the
      old "MTP acceptance" line was the lookup drafter; the 1435/1011 declines
      are lookup misses. Same 8k summary: lookup 1.12 t/s / 251 declines vs
      DFlash2 **2.17 t/s / 0** with the request model set to
      `qwen3.8-dflash2:27b`. The engine now labels `lookup` and counts the
      reasons; the MTP path realigns/crops a head that ran ahead.
- [ ] TurboQuant AIE kernel: **now justified** -- the attention stage is ~99%
      KV-stream (4.13), so a 4-bit KV row targets the dominant term, not the
      ~20% 4.10 assumed. Quality is gated (4.11). Prototype 4-bit first.
- [ ] TurboQuant 3-bit 100k gate: only if the kernel/memory case appears.
- [ ] Kernel work deferred: lower-bit weights, Qwen3.6-MoE Q8_0.

## 9. Reproducing the tests

All tests used the model tree at `/home/opencode/models` and the patched engine
in `/tmp/opencode/flmtest` (a copy of the portable tree).

- Long-context fact/language check: Russian document with a secret code at the
  start, question at the end; compare hybrid vs
  `FLM_Q38_DECODE_VIA_PREFILL=1`.
- Prefix cache: two requests, same `system` document, different `user` questions;
  watch `usage.flm_prefix_cache` and the `Prefix cache:` log lines.
- Boundary check: `-c 131072` must warn `at most 130816`, and no request may
  broadcast 1024 prefill blocks (`gen_prefill_attn_seq` throws).
