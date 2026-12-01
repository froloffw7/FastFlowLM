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
  DFlash2. DFlash2's own sliding window is 2048 and works at any context.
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
5. MTP head with a sliding window: it accepted 5.2/7 at 4k, well above DFlash2's
   3.4. Windowing its 16k replay (<=1023 chunks) could give a learned, higher-accept
   drafter without the DFlash2 package. Medium host work, no kernels if the replay
   window is a host parameter.
6. Context-reset cost and prefill/chunk/tuning knobs (small).

## 8. Kernel-level work (not done)

- **Weight bandwidth / lower-bit weights for the delta layers** (75% of the cycle,
  ~11.5 GB streamed per verified block). A better DMA schedule or a 3-bit format
  would move the floor; quality and layout work required.
- **Larger verified block** (16 rows instead of 8): shares the delta stream over
  more rows, but needs a 16-row delta/attention bitstream and `lm_head` shape.
- **Decode-shaped attention/GEMM** (M = 8/32 instead of 128 query rows): helps the
  ~20% attention share, not the delta stream; lower ROI than it first looked.
- int8 KV first (2x bandwidth/memory on the ~20% attention share, simpler);
  TurboQuant/int4 later (~4.5x memory, needs rotation/LUT in the AIE kernel).
- Q8_0 weights for Qwen3.6-MoE: the engine already has Q8_0 hooks (lm_head,
  weight descriptor); use a Q8_0/BF16 GGUF source and prefer partial Q8_0
  (attention + shared expert + lm_head) over a full 35B Q8_0 (~38 GB weights).

## 10. Approved next plan

- [x] Combined drafter: lookup (>=6-token suffix, full 7-token continuation) then
      DFlash2. Copy 4.43 t/s / accept 6.62; free-form unchanged at 2.12 t/s.
- [x] DFlash2 window A/B: 4096 is worse than 2048; keep 2048.
- [ ] MTP head with a sliding window: it accepted 5.2/7 at 4k, well above DFlash2's
      3.4. Window its 16k replay (<=1023 chunks), keep a ring cache, and re-base
      positions; no kernel change if the replay window is a host parameter.
- [ ] Kernel work deferred: delta weight bandwidth / lower-bit weights, larger
      verified block, int8 KV/TurboQuant, Qwen3.6-MoE Q8_0.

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
