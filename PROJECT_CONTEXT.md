# Project context — checkpoint 2026-12-04

Resume file for the FastFlowLM / Qwen3.8-27B long-context work and the croft
editor protocol. Details live in `QWEN38_LONG_CONTEXT.md` (model/kernel
measurements) and `CROFT_EDIT_PROTOCOL.md` (editor protocol). This file is the
short state of play.

## Repository state

- Branch `main`, HEAD `6e3188bf`.
- Working tree clean except the pre-existing untracked `strace.sh`.
- Recent commits, newest first:
  - `6e3188bf` delta: add a stream-only build for the host harness
  - `3f7da823` dflash: add a q8nx drafter build path
- The DFlash2 drafter-context save/restore (D1) was implemented, measured
  neutral and reverted; it is not committed.

## Measured 2026-12-04

### DFlash2 drafter: Q4_K vs Q8 (q8nx)

The Q8 path is opt-in (`FLM_DFLASH_Q8=1`, `dflash_weight.q8nx`,
`dflash_mm.xclbin`). Q4_K stays the default.

| run | Q4_K | Q8 |
|---|---|---|
| 17k fix, accept / decode | 4.29 / 2.93 t/s | 4.29 / 2.88 t/s |
| 100k warm, accept / decode | 3.60 / 2.19–2.21 t/s | 3.50 / 2.29 t/s |
| drafter size | 1.21 GB | 2.06 GB |

Q8 does not raise acceptance on either task; the ±5% decode difference is
noise. The drafter's precision is not the limit. The isolated Q8 kernel check
(host, 512x512) passes at cos 0.999832.

### D1: drafter context in the prefix slot — closed

Saving/restoring the DFlash2 context in the prefix slot (220 MB) restores the
cold acceptance (5.0 vs 4.84 on 17k) but the 2047-row context attention costs
the same, so t/s is flat (3.62 vs 3.69 on 17k; 2.19 vs 2.21 on 100k warm).
The engine's cold-start choice is already near optimal.

### Delta verify: stream vs full (layer 0, 8 rows)

| build | time | note |
|---|---|---|
| staged bcol (`21245c0e`, production) | 13 ms | A/B 3x, stable |
| source clean build (`fe4adc48`, same 305 770 B) | 13 ms | bytes differ, speed identical |
| stream-only (weights DMA, no dequant/mmul) | 9 ms | ~35 GB/s |
| full 8-row verify, 48 layers (`DECODE_PROFILE=1`) | 502 ms | 10.46 ms/layer, 30.8 GB/s |

The delta layer is stream-bound and already at 88% of the stream-only ceiling.
Compute is ~4 ms of the 13; the compile-flag split (DEQUANT_ONLY/MMUL_ONLY) is
not usable (it perturbs the pipeline: 293/40 ms). Kernel/compute work on delta
is closed.

### 8-row verify profile (17k, `DECODE_PROFILE=1`)

| part | time | share |
|---|---|---|
| delta.dispatch (48 layers) | 502 ms | 32% |
| lm_head_8 | 32 ms | 2% |
| delta host (write_x/state/read/widen/carry/join) | 14 ms | 0.9% |
| unattributed (16 attention + commit) | ~1040 ms | 65% |
| TOTAL verify pass | ~1590 ms | |
| DFlash2 drafter (outside the pass) | ~360 ms | |

`attn.dispatch` is 0: above 16 384 rows the verify replay cannot use the
decode attention (`npu_attn_layer`), and the engine substitutes the 512-row
prefill attention core (`long_context_attn`) for the 16 full-attention layers.
That is the ~1.0 s inside the unattributed block. Host/launch is 0.9%, not a
lever.

## Decisions

- **D2 (int8/Q8 drafter): closed.** Neutral acceptance, 2x weights; kept as an
  opt-in path with the neutral result recorded in `3f7da823`.
- **D1 (drafter context restore): closed.** Neutral speed; reverted.
- **GPU route: dropped.** The 860M also drives the desktop; a model on it makes
  the machine unusable.
- **Host/launch: closed.** 0.9% of the pass.
- **Delta kernel/compute: closed.** Stream-bound at 30.8/35 GB/s.
- **Croft protocol v1 frozen** in `CROFT_EDIT_PROTOCOL.md`; review mode
  deferred pending maintainer approval.
- Q8/Q4 and the stream-only harness are the only new dev-kit pieces; the
  production NPU config is unchanged: Q4_K drafter, bcol, `top_k=8`,
  2.212 t/s / accept 3.60 at 100k warm.

## Long-context decode attention: 17k win, 100k map (2026-12-04, session 2)

### 17k: host-only replay split (committed)

The 10-bit chunk limit is per **descriptor**, not per pass. `_replay_kv_cache`
now splits a pass above 1023 chunks into token-major ranges of at most 1023,
reuses four BD pairs, and waits for both MM2S channels before reusing one. The
wait is a TCT wait, so only the **last** descriptor of a channel emits a token;
`issue_token=false` on the replay was the first hang. The <=16k path is
byte-identical to the old single descriptor.

`decode_window()` = 32768 is the measured path crossover: the decode replay is
~0.022 ms/token + ~173 ms fixed across the 16 layers; the prefill hybrid is
~1.04 s at 17k and ~1.0–1.2 s at 100k. Above 32768 the verifier keeps the
prefill core, so the 100k production path is unchanged.

17k `c_review128.json`, `DECODE_PROFILE=1`, same prof build:

| path | pass | attn | 128 tok | t/s |
|---|---|---|---|---|
| old, prefill core | 1600 ms | ~1046 ms (unattributed) | 56.6 s | 2.26 |
| new, decode + split | **1097 ms** | **544.5 ms** | **42.4 s** | **3.02** |

-503 ms/pass, +33.6% t/s. The split is exact: on a 228-token prompt the
cap=4 split and the single descriptor returned byte-identical text. 100k warm
on the new engine is 2.188 t/s vs production 2.211 (profile overhead).

### 100k: where the attention time goes

Warm 100k, `PREFILL_PROFILE=1`, hybrid at L=8 (attention = 2154 ms/pass):

| stage | ms/layer | ms/pass |
|---|---|---|
| `attn:gate` — attention core + gate | 84.1 | **1345.6** |
| `attn:mlp` — M=512 up/gate/down | 32.7 | 523.9 |
| `attn:append_rows` — M=512 qkv_z + RoPE/append | 11.2 | 179.8 |
| `attn:o` — M=512 | 6.5 | 104.6 |

The core scales nearly linearly (16.7 ms/layer at 17k → 84.1 at 100k, 5.8x
context), and is **not mmul-bound**: it is softmax/mask/stream-bound.

### Row-bound: implemented, correct, small

`L_valid` RTP + 8-row `_attn_qk8`/`_attn_fv8`: the kernel skips the padded
8-row block and the fully-padded CTs while still draining the KV locks. RTP
`l_valid = 11936`; the 17k forced-hybrid answer is **byte-identical** to the
old hybrid (427/427 chars). Measured only 16.66 → 16.21 ms/layer in
`attn:gate` (pass 1600 → 1578 ms, −1.4%): the skipped work is ~1 ms of the
16 ms softmax/mask. Expected 100k gain ~2–3%, not the hoped 2x. Kept as a
correct small win; the xclbin/RTP must ship together (protocol change).

### Next: two dedicated kernel projects

- **M=8 projections** (the 808 ms of M=512 qkv/o/MLP at 100k): expected
  +31% (2.19 → ~2.87 t/s). The verify layer's M=8 projection/MLP is fused
  into one `attention_layer.xclbin`, so this is a standalone projection
  bitstream extracted from `gated_attention_verify/iron`. The extraction is
  cheaper than it first looked: `qkv_stage.O_out` already writes the o y to
  DDR, and `QKV_out`/`Z_out` are ports that can be redirected to a shim
  instead of RoPE/gate. Dataflow per layer, three host dispatches:
  1. qkv/z: x (post-input-norm) → `x_replay_mt.x_in(0)`; qkv_stage QKV_out
     (pre-RoPE |k|v|q|) and Z_out halves → shims; weights qkv/z.
  2. host: qkv_post_rope, append k/v, prefill core, apply_gate → gated row.
  3. o: gated → `x_in(1)`; qkv_stage O_out (h1) → DDR; weights o.
  4. host: post_norm(h1) → hn.
  5. up/gate/down: hn → `x_in(2)`; glu keeps `x_in(3)`; down y → O_out;
     h2 = h1 + down on the host; weights up/gate/down.
  The rms/RoPE/gate/attn tiles are removed; the xclbin keeps proj/x_replay/
  qkv_stage/glu. Prototype + exact port list: `/tmp/opencode/m8_proj/`
  (`PLAN_M8.md`). Prompts keep the M=512 `dequant_mm`.
  **Status: the prototype builds `proj.xclbin` (306426 B, 2376-line MLIR);
  the M=8 `proj_main` uses the same weight BO the hybrid already passes
  (`dev->weights()`), and its bcol RTPs are at 16384/32768.**

  **Standalone extraction is blocked by the x replay.** `proj_x_replay_mt` is
  one closed per-layer cycle: qkv/o/up share a staging buffer and one
  `prod_lock` initialised to the last phase's credits, the inbound BD of each
  phase takes its credits and the replay channels return them; the phases
  share `S2MM[0]` and are told apart by arrival order. Splitting the layer into
  three host dispatches (qkv -> o -> up/down) leaves the qkv dispatch's cycle
  waiting for the o/up x: the app hangs. Making every phase `dedicated` needs
  80+96+80+272 = 528 KiB in MT[2] (>512) and still needs a per-dispatch lock
  reset. The WIP host op/sequence and layer-stack wiring are behind
  `FLM_Q38_PROJ8` and off by default; production keeps M=512.

  **Chosen path: a fused M=8 + prefill-core bitstream.** Keep the verify
  layer's projections/MLP and the x replay as one on-device layer (the phase
  cycle stays intact), and replace the 16-key decode attention column with
  `gated_attention_prefill`'s long-context core in the same xclbin. The host
  only sends x/weights and reads h2; the prefill core reaches 100k with its
  128-key blocks. Key design question: CT floorplan -- the prefill core's
  `attn_aie.py` uses 32 CTs (4x8), the M=8 proj engine 16 (cols 0,1,6,7), the
  rms/rope/gate cols 2,3, the decode attention cols 4,5; the prefill core
  overlaps the proj CTs, so the fused unit needs either a per-CT mode
  (proj_main + attn.o) or a prefill re-tile onto the free CTs.
- **KV-parallel core** (the 1345 ms softmax/mask): the 8 CTs split the key
  range instead of query rows, with an online-softmax reduction. Larger
  redesign, the only way to cut the dominant 62%; potential +100–170%.

Do M=8 first, then KV-parallel. Neither is a host-only continuation.

## Artifacts

`/home/opencode/patched/`: bcol xclbin `21245c0e…`, diagnostic engine
`d5f17d06…`, `install_bcol_top8.sh`, `gguf_tensor_names.py`.

Q8: `~/models/models/Qwen3.8-27B-DFlash2-NPU2/dflash_weight.q8nx`,
`/tmp/opencode/flm_d1/xclbins/Qwen3.8-27B-NPU2/dflash_mm.xclbin`; the source
build is `3f7da823`.

`/tmp/opencode/flm_d1`: portable tree with the Q8 + stream-only-capable engine.

## Environment / toolchain

- Kernel toolchain: `~/flm-toolchain` (pinned mlir-aie, Peano 22, Python 3.12);
  `xclbinutil` at `/tmp/opencode/xrt/root/usr/bin`; XRT runtime at
  `/tmp/opencode/xrt/root/usr` (`lib/x86_64-linux-gnu`).
- `make` does not track `MODEL_TYPE`/flag changes: `make clean_all` between
  kernel variants (`DECODE_PROFILE`, `STREAM_ONLY`, `WEIGHT_Q8`).
- Delta kernel source: `flm-dev-kit/FLM_Xclbin/Qwen3_8/gate_delta_net_verify`.
- Engine source: `flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu`.
- Protocol: `CROFT_EDIT_PROTOCOL.md` (v1).
- Host `/opt/fastflowlm` is read-only in this sandbox; install on the host.

## lq=8 prefill core (2026-12-04, session 3)

`Qwen3_8/gated_attention_prefill_lq8` is a second prefill bitstream: 64-query
rounds (`QChunk=64`), 8-row CTs (`lq=8`), same 128-key broadcast (`KV_CHUNK`).
The host template is `gen_prefill_attn_seq<Layout,QChunk>` /
`prefill_attn_op_t<Layout,QChunk>`; `prefill_attn_block` uses it for `L <= 8`
under `FLM_Q38_LQ8`, prompts keep lq=16.

100k warm: **2.19 → 2.53 t/s (+15.8%)**; core `attn:gate` 84.1 → 63.2 ms/layer
(−24.7%), pass 2679 → 2339 ms. The warm 88-token answer is **byte-identical**
to the lq16 run (235/235 chars). Cold 100k: 1345 s prefill, 1.414 t/s
(lq16 1.234). RSS 26.4 GiB, available 20.5 GiB.

The standalone M=8 projection path was **closed and reverted**: `proj_x_replay_mt`
is one closed per-layer phase cycle, so a three-dispatch host split hangs;
all-dedicated phases are 528 KiB > MT[2]'s 512. The fused M=8 + prefill-core
idea was also dropped: the prefill and verify use the eight MTs for
incompatible roles (per-column q/KV/o vs per-function proj/x-replay/qkv),
so it is a new array floorplan, not a merge. `proj8_*` is deleted.

Next lever: **KV-parallel prefill core** — split the 100k keys across the
columns and combine partial softmax (max/sum/y), instead of one CT walking the
whole context. Core is 63.2 ms/layer; the projection/MLP path is now the
smaller share.

## KV-parallel prefill core (2026-12-05, session 4) — implemented, gate FAILED

`Qwen3_8/gated_attention_prefill_kvpar` + `FLM_Q38_KVPAR=1`. Six key-range
columns (0,1,2,4,5,6), q hubs at 3 and 7 (the lq=8 broadcast span), four
passes (one KV head each), six q heads per pass as two groups of three, fp32
partial `(max, sum, y)` per range combined on the host. Default off; lq=8,
lq=16 and production untouched.

17k, `FLM_Q38_FORCE_HYBRID_ATTN=1`, `c_review128.json`:

| core | attn:gate | pass (decode-prof) | decode t/s | DFlash acceptance |
|---|---|---|---|---|
| lq=8 | 18.5 ms/layer | 1606 ms | 2.20 | 3.38 |
| kvpar | **10.4 ms/layer** | **1486 ms** | 1.42 | **1.65** |

The core is 1.8x faster and the pass shorter, but draft acceptance halves and
the end-to-end is worse; 2k FORCE_HYBRID likewise (acceptance 0.73 vs 1.82) and
the answers diverge. **The gate is acceptance, and it fails.**

The standalone driver (`gated_attention_prefill_kvpar/host/kvpar_test.cpp`)
shows the device matches a single-walk bf16 emulation to cos 0.9999975, but
that arithmetic is not the lq=8 core's: the per-range `l` is ~1-2 % off the
exact fp32 sum (`calculate_l8` sums 128 exp terms through a bf16 mmul) and the
per-range max/exp quantisation differs from the global running-max walk.
lq=8 and lq=16 agree byte-for-byte with each other; any split changes the
rounding enough to move the verify argmax. So the "fp32 partials ~1e-6" hope
underestimated what the drafter/verifier pair needs.

Kernel/iron lessons worth keeping (see the unit README): shim BD ids are per
tile (K 0..3, V 4..7, partial 8..11; the 264 KiB whole-dispatch partial
descriptor is fine -- the hang was the partial BDs being posted *after* the
group waits, which starved the memtile's output path); the CT `y` is
dim-tile major; RTPs must be read **after** the q acquire (the cores loop, so a
read before the lock sees the previous dispatch); a fully masked block needs the
`-1e30` max seed or `exp2(0)=1` adds 128 phantom keys.

Next if this is revisited: the only way to keep acceptance is to make the
reduction reproduce the single-walk accumulation, i.e. no key split at all, or
a different contract with the drafter. The per-layer speed is there; the
numerics are the wall.

## Next: head-parallel verify core (design frozen 2026-12-05)

The KV-parallel gate failed on acceptance because any key split changes the
bf16 rounding away from the lq8/lq16 single walk. Head-parallel avoids the
problem by construction: do not split keys at all, split the **24 q heads**
across the 24 computing CTs.

**Arithmetic.** Each CT runs the lq8 block loop verbatim for exactly one head:
8 rows, 128-key blocks in increasing order, the same mask, bf16 exp against a
global running max, bf16 V, fp32 l/y. No partial and no combine, so every
head's `o` is the lq8 computation bit for bit; acceptance must come back at
3.38 (17k) unchanged. This is the whole point and the gate.

**Floorplan.** Six compute columns (0,1,2,4,5,6) x 4 CT rows; hubs stay at 3
and 7 (q relay, their CTs idle). Heads are 4-head contiguous chunks so every
sub-pass uses all four rows where possible:

    c0 [0-3]   kv0          c3 [12-15] kv2
    c1 [4,5 | 6,7] kv0+kv1  c4 [16,17 | 18,19] kv2+kv3
    c2 [8-11]  kv1          c5 [20-23] kv3

c1 and c4 have two sub-passes, the rest one -> 8 sub-passes, critical path 2L
key-walks per CT against lq8's 6L (3x), traffic 8L against 12L (1.5x less
aggregate, ~4.5x less per shim).

**q.** Per sub-pass a column needs its 3-4 heads: 12-16 KiB. The half's hub
(IT3 for 0-2, IT7 for 4-6) receives one block per (column, sub-pass) from DDR
on its ch0, keeps them in q_mem, and forwards each column's block on its own
MM2S channel (0..2) to that column's four CTs; a CT reads its slice at
`row * 4 KiB`. The per-column sub-pass counts are compile-time (1,2,1,1,2,1),
so the hub's per-channel BD chains are static. CT q buffer 16 KiB.

**K/V.** Per column per sub-pass one K and one V descriptor over that column's
KV head (no range split). The two double columns stream two KV heads in
sequence on the same two channels.

**o.** No combine. Per sub-pass the CT writes its head's 8x256 bf16 (mmul
dim-tile order) to the MT, whose o BD (the lq8 transpose dims) writes
`[row][head][dim]` rows into the engine's `o_rows` BO at the head offsets.
For 2-3-head sub-passes the idle rows write nothing.

**Engine.** A new op shaped like `prefill_attn_op` (no partial BO, no combine;
`run()` writes `o_rows` straight through) behind `FLM_Q38_HEADPAR`, `L <= 8`.
RTPs stay the four lq8-style words; the head/kv table is compile-time in the
kernel, so no new RTP words.

**Expected (estimates, to be measured).** 17k FORCE_HYBRID: core 18.5 ->
~6-8 ms/layer, pass 1606 -> ~1430, ~2.5 t/s (kvpar measured 10.3 ms for a
4L stream; this is 8L, so a little slower than kvpar). 100k: core 63.2 ->
~30-40 ms (traffic-bound at 8/12 of lq8), pass 2339 -> ~1900, ~3.1 t/s, with
acceptance unchanged. Modest next to kvpar's 1.8x core, but it is the only
split that keeps the drafter's arithmetic.

**First gate.** 17k FORCE_HYBRID, same prompt: acceptance must be exactly 3.38
and the answer byte-identical to lq8. A stronger unit gate: run the lq8
xclbin and the head-parallel xclbin on the same synthetic q/KV/L_begin and
compare `o` bit for bit (the harness already has the synthetic generator and
the CPU reference).

### Head-parallel implemented (2026-12-05) — bit-exact, 17k gate passed

`Qwen3_8/gated_attention_prefill_headpar` + `FLM_Q38_HEADPAR=1`. Six compute
columns x four CT rows, one q head per CT, hubs at 3/7 relay four-head q blocks;
two-head sub-passes on columns 1 and 5 drain their idle rows. No partial, no
combine.

The standalone driver runs this bitstream and the production lq=8 bitstream on
the same synthetic q/K/V and compares every bf16 of `o`: **0 mismatches** at
`L_begin` 0, 7, 63, 127, 128, 129, 500, 1000, 2048, 4096, 8192, 17000 and at
`L` 1, 5, 7, 8. The one real design trap was the CT q layout: the lq=8 q
broadcast stores dim-tile major, so a row-major hub relay gives cosine 0.9997
(close enough to look right) but not bit equality; the hub now applies the same
permutation.

17k, `FLM_Q38_FORCE_HYBRID_ATTN=1`, `c_review128.json`:

| core | verify attn core | verify pass (TOTAL) | decode t/s | DFlash acceptance |
|---|---|---|---|---|
| lq=8 | 18.5-20.5 ms/layer | 1622 ms | 2.20 | 3.38 |
| headpar | **10.0-10.4 ms/layer** | **1477 ms** | **2.43** | **3.38** |

100k A/B, same 98381-token request, fresh server, `cr100_a` then warm
`cr100_b` (`FLM_TQ_SIM_BITS=0`, selector top-8):

| phase | lq=8 | headpar |
|---|---|---|
| verify core, warm | 61.5-62.0 ms/layer | **24.8-27.0 ms/layer** (2.45x) |
| warm decode | 2.539 t/s | **3.333 t/s** (+31%) |
| acceptance, cold / warm | 2.85 / 3.60 | 2.85 / 3.60 |
| answer, cold / warm | baseline | byte-identical |

At 2k: acceptance 2.33, identical answer, 2.99 t/s. So the core is 1.8-2.45x
faster **with the drafter's arithmetic unchanged**, which is what the key split
could not do. The 100k warm decode beats the "~3.1 t/s" estimate; the remaining
pass time is now dominated by the 48 delta-net layers (about 10500 us each)
and the CPU projections, not by attention.

Decision point: the opt-in core is gate-clean and faster at both ends. Whether
it replaces lq=8 in the shipped/test tree is a separate step (stage the xclbin
and flip the default; `main` is still lq=16 with lq=8 opt-in).

### Head-parallel vs the cache pitch (2026-12-05)

Forcing the standalone driver's cache pitch (`HEADPAR_MAX_L`) to 20000 and
128000 at `L_begin` 505 and 17000 still gives **0 mismatches** against the
production lq=8 bitstream, so the head-parallel core is exact at the pitches a
128k context uses. Engine level, the same 17k request at `-c 20000` and
`-c 131072` produces **different answers** (acceptance 3.38 both), but
headpar@20k == lq8@20k and headpar@131k == lq8@131k byte for byte. So the
cache-size-dependent output is shared by lq=8 and production lq=16; it is not a
head-parallel regression. The long-context path already carries `9731632a`
(split replay, skip padded prefill rows) in the engine .so and the Dec 4
prefill xclbin, but the released 0.14 `flm-real` frontend is not rebuilt from
this tree -- worth checking before blaming the verifier.

### Croft MTP tool-call: request `tools`, not the frontend or head-par (2026-12-05)

Rebuilt `flm-real` from `src/` (HRX, portable, 1.0.15) and replayed the exact
Croft system prompt + task from `deadpar(mtp-16k).croft-pair-session.log`
(8 044 prompt tokens, messages only). Result: a review, not a tool call, on

  * our headpar engine with `FLM_Q38_HEADPAR=1` and with it off (byte-identical),
  * the 0.14 frontend and the rebuilt frontend (byte-identical),
  * the profiling and clean engine builds (byte-identical),
  * the stock 0.14 engine with its own `.0.14` xclbins.

Adding the `Read` tool that Croft advertises (`--tools Read,Grep,Glob`) to the
same request reproduces the failure on **every** stack, including stock 0.14:
`finish_reason: tool_calls`, `Read({"file_path":"word-switcher.cpp"})`. So the
MTP "срыв" is the request's tool schema, not the frontend rebuild and not the
head-parallel core; the `.croft-pair-session.log` records only the messages, not
`tools`. To compare engines fairly, run the Croft session with
`FLM_LOG_CONTENT=1` so the exact body is logged, then replay it.

### Croft comparisons: the default sampler, not the engine (2026-12-05)

Croft (the pair-session client) does not send `temperature`; the Qwen3.8 MTP
engine's loader default is `temperature = 0.7`, `top_k = 20`, `top_p = 0.8`,
`pre_penalty = 1.5` (`src/common/AutoModel/modeling_qwen3_8mtp.cpp:62`). Every
Croft turn is therefore a random draw: the tool-call turn, the acceptance
3.67 vs 2.59, and the "16k answers better than 128k" comparison are different
samples, not engine differences.

Evidence. The same request **with `temperature: 0`** is byte-identical across
three runs and across our engine / rebuilt frontend / 0.14 frontend / stock 0.14
engine, and `FLM_Q38_HEADPAR=1` == off. The same request **without temperature**
(what Croft sends) differs every run: our engine 1.93 / 1.73 / 1.49 acceptance,
stock 0.14 1.93 / 1.50. A proxy that injects `temperature: 0, top_k: 1` makes
two no-temperature requests byte-identical again (2.59 both).

So all head-parallel gates (they run with `temperature: 0`) stay valid; Croft
needs the proxy (`/tmp/opencode/greedy_proxy.py <listen> <upstream>`) or a
client-side temperature before any A/B is meaningful. Separately, the server
ignores a top-level `"system"` field: Croft's dflash2 body carries the system
prompt there, so those turns lose it while the mtp body keeps it in `messages`.

### TODO: top-level `system` shim -> 400

`src/server/rest_handler.cpp` now adopts an Anthropic-style top-level `system`
(string or `{type:"text"}` blocks) when the OpenAI chat request has no leading
system/developer message, and logs a `[WARN]`. Verified: the Croft Anthropic
body and the OpenAI body now give byte-identical answers (8 044 prompt tokens,
temperature 0). **TODO: once Croft pins the OpenAI wire (system in `messages`),
replace the shim with a 400** ("Unrecognized request argument: system; use
messages[role=system]"). The shim is marked with that TODO in the source.

### T=0 is deterministic per configuration, not per model (2026-12-07)

Measured with `flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu/tools/l1_vs_l8.cpp`
against the production engine (`/tmp/opencode/flm_src/lib`, the build that ran
`crt4096_hp`), on real text from `word-switcher.cpp`:

- **Batch width.** The same prefix and the same 8 ids, argmaxed in fp32 inside
  `verify_cpu`, disagree at `L=8` and `L=2` on **1 of 70 rows**. The row is a
  true tie: top-2 margin 0.000, `L=8 -> 87`, `L=2 -> 2416`.
- **Tail.** Different rejected drafts in the same batch do not move rows 0/1:
  **0 of 70**.
- **Partial commit.** A forced accept=3 (commit 4) followed by a delta-net
  fold gives the same next token as a clean sequential decode of the same
  prefix: **0 of 4**.
- **Precision.** Plain `forward()` samples the bf16 copy of the row
  (`_verify_window` writes `(bf16)last[i]` into `logits`), while speculation
  commits fp32 argmaxes; a declined cycle falls back to `forward()` + `_sample`.
  So one reply mixes two precisions, and where depends on the drafter (MTP's
  lookup misses decline more). fp32-vs-bf16 flips: 3 of 280 rows, all at
  margin <= 0.125.

The width result is the important one: **fp32 everywhere would not fix it**,
because the batch's fp32 rows themselves depend on `L`. Bit-identical
`spec == plain` needs per-row lm_head/attention; the engine's own numbers put
that at ~204 ms against 29 ms per verify dispatch, which is the trade
speculation exists to avoid.

Consequences, all at T=0, same prompt (8 044 tokens after the fenced request,
`presence 0`, no thinking):

- plain 6 018 chars / 15 NOTE, DFlash2 8 637 / 19, MTP 6 087 / 15; plain vs
  DFlash2 share a **432-char** prefix, MTP vs DFlash2 diverge at 190.
- llama.cpp (`UD-Q4_K_XL`, `prompt_tokens` 8 044, same template) gives a third
  answer: 3 424 chars / 6 NOTE, and it answers in Russian on the English
  system prompt.
- Byte-identical A/Bs therefore hold only **within** one configuration
  (headpar on/off, lq8 vs lq16, rebuilt vs stock frontend). The drafter and the
  spec/plain switch are part of the configuration, not a free variable.

Policy: quality runs use plain decoding (`FLM_DISABLE_SPECULATION=1`);
throughput runs use speculation; A/B only spec-vs-spec, and never compare the
answer text across drafters, quantizations or the spec/plain switch.

### L=12/16: the cache side is ready, the drafter is the gate (2026-12-07)

`npu_delta_layer` keeps window 0's arena and conv-out (`6dd6be49`), so a tiled
verify window lifts an accepted prefix up to one tile instead of re-prefilling
it through all 64 layers; a wider commit still rolls back. A 12-row verify
with a forced partial accept lands on the same next token as a clean
sequential decode -- 9 windows, 0 flips (`tools/l1_vs_l8.cpp`).

It cannot be used end to end: every drafter clamps the depth at 7 --
`speculate_lookup`'s `spec_mod->max_steps()`, and `npu_lm_head_8::ROWS - 1` for
the lookup and DFlash2 paths. Probe on 400 tokens of `word-switcher.cpp`,
16 cycles, greedy:

| drafter | k asked | accepted/cycle | t/s |
|---|---|---|---|
| MTP head | 7 | 2.62 | 3.80 |
| MTP head | 11 | 2.62 (clamped to 7) | 3.81 |
| DFlash2 | 7 | **3.50** | **4.21** |

So L=12/16 needs an 11-step MTP head or a 12-row DFlash2 block first, and the
L=12 kernel tile swap after that. Until one exists the lift stays dormant, and
the measured win is the drafter: DFlash2 over the MTP head.

### M=8 fused projections: the CT budget closes both routes (2026-12-07)

The verify layer's M=512 projections cost 773-808 ms of the 2679 ms 100k pass;
an M=8 engine would cut them to ~173. Two fused designs were checked:

- **Static 16/16 split.** The prefill core is 4 CUs x 8 CTs and splits the 24 q
  heads over the CUs (`prefill_attn_sequence.cpp`: `Passes = Heads/num_cu = 6`).
  Two CUs mean 12 passes, so the attention phase doubles: 1345 -> 2690 ms
  against a 600 ms projection saving -- 1.71 vs 2.19 t/s.
- **Per-CT mode** (both kernels on every CT, selected by a mode RTP). A
  dispatcher prototype builds and links (`/tmp/opencode/dispatch_proto`,
  `proto.xclbin` 7 857 B: two kernels in one core's ELF, `if (mode[0]==0)`).
  But the buffers do not fit: attn ~52.8 KiB + proj ~25 KiB = **~77.8 KiB
  against 64 KiB per CT**. Slimming y to bf16 (-8 KiB) and q to 16 rows per CT
  (-8 KiB) reaches ~61.8 KiB with no headroom, and both cuts change numerics
  or the pair mapping.

So the fused unit is shelved unless the buffers are redesigned. The measured
wins stay the drafter (DFlash2), `b_col` and selector top_k=8.

## TurboQuant 4-bit KV: kernel complete, MT layout open (2026-12-08)

The kernel side is done and gated; the unit's DMA layout is the only open
item. Branch `tq4-kv`.

**Proven.**

- Rotated-domain arithmetic (`verify/npu/tq4.hpp`): q.k = (g q).c * rms and
  y = f(sum p rms c), with g = W D / sqrt(n). Host gate against `tq_sim`:
  worst 3.3e-4 of |q||k|, AV within bf16.
- `tq4_aie.h` and the attention kernel's K and V paths compile for aie2p;
  core text 13 088 B with TQ4.
- A standalone unit (`/tmp/opencode/tq4_block`) runs the dequant on hardware:
  **2.9e-7** against the CPU on real packed data.
- Packed row format (`tq4_plane.hpp`): 136 B key row = 128 B indices + f32
  rms + pad; 2176 B per 16-key chunk. The CT in buffers drop 16 KiB -> 4.3 KiB.
- The TQ4 attention bitstream builds and fits: 468 762 B (base 298 778 B).
- On the real unit the first K and V chunks match the host exactly
  (0.1611 vs 0.1619, 0.4766 vs 0.4773).

**Open: the MT -> CT window layout.** One merged [K|V] shim BD, one MT
receiver per buffer and the lock counts recomputed (`e3096717`) make the run
12 ms instead of a 62 s deadlock, but only the first 2176-byte chunk is
non-zero; every later chunk's RMS reads 0, so the softmax denominator hits 0
and the output is NaN. The MT write pattern `(128,136)` and the CT read
pattern `(16,1088)` disagree beyond chunk 0.

Next: dump the MT in-buffer (a debug BD or a kernel probe that reads raw
addresses), compare with the expected 128 x 136 layout, and fix whichever side
is wrong. Then the V path, cpu_ref A/B, and the 17k/100k measurement.

**AIE/DMA gotchas paid for here.** A BD whose inner dimension is not a multiple
of 8 bytes never completes (646 hung, 648 worked); the BD inner dimension is
limited in bytes (544 bf16 elements = 1088 B rejected, 272 accepted); an
`external_func` argument type must be the exact memref the CT buffers use; the
kernel Makefile does not track `-D` flags, so switching KERNEL_ARGS needs
`rm -rf build`; AIE C++ has no `sqrtf` and no calls (everything inlined).
