# Project context — checkpoint 2026-12-02

Resume file for the FastFlowLM / Qwen3.8-27B long-context work and the croft
editor protocol. Details live in `QWEN38_LONG_CONTEXT.md` (model/kernel
measurements) and `CROFT_EDIT_PROTOCOL.md` (editor protocol). This file is the
short state of play.

## Repository state

- Branch `main`, HEAD `bf1274ea`.
- Working tree clean except the pre-existing untracked `strace.sh`.
- Recent commits, newest first:
  - `bf1274ea` docs: freeze the croft edit protocol v1
  - `358e1cc3` server: log the completion timestamp after `Request done`
  - `b6368916` spec: label lookup declines and realign a runaway MTP head
  - `33f74f51` docs: clean 100k A/B isolates bcol+top_k as the production win
  - `9edee6e8` docs: 4-bit TurboQuant passes the 100k quality gate
  - `c0da3e6b` verify: host TurboQuant KV probe (WHT + Lloyd-Max)
  - `08b934e3` dflash: allow `selector_top_k` override
  - `7e1b7e34` verify: fix commit-prefix guard for tiled delta windows
  - `d71068e7` docs: delta b_col win and L=16 limits
  - `5db71300` delta: drop the unused b_col cache on the mmul path

## Artifacts

`/home/opencode/patched/`:

| file | sha256 | note |
|---|---|---|
| `deltanet_layer.xclbin` | `21245c0e6ca6ff233ee0e7192b3ac36d78e341fecf95d966cd258a7e2ff15d90` | bcol delta kernel, 305 770 B |
| `libqwen3_8mtp_npu.so` | `d5f17d06cebbba345f79747c6aa26a715eafe50b11b185bb241249f6439efd31` | selector env + can_commit_prefix + decline diagnostics + dormant TQ probe |
| `install_bcol_top8.sh` | — | backs up `.stock-20261201`, copies both, prints systemd/env notes |

The clean 100k A/B used the pre-diagnostics engine `9bd709b8...`; the staged
engine is the same paths plus stats/realign changes. `/opt/fastflowlm` is
read-only in the sandbox and there is no sudo here — the install script must be
run on the host.

## Measured results (100k, Qwen3.8-27B, DFlash2, 14 GiB / 1 slot)

`cr100`, 98 381-token document, 128 / 86 generated:

| run | cold prefill | cold decode | cold accept | warm prefill | warm decode | warm t/s | warm accept |
|---|---|---|---|---|---|---|---|
| shipped bf16 | 1326.6 s | 104.8 s | 2.74 | 4.91 s | 44.7 s | 1.968 | 3.39 |
| **clean bf16 (bcol+top8)** | 1353.1 s | 103.0 s | 2.85 | 5.00 s | **39.8 s** | **2.212** | 3.60 |
| 4-bit TQ probe | 1456.6 s | 102.9 s | 2.85 | 5.04 s | 37.2 s | 2.313 | 3.63 |

- Production win is **bcol + `selector_top_k=8`**: +12.4% warm, same answer.
- 4-bit TurboQuant passed the 100k quality gate (same diagnosis/fix), but the
  probe adds host work and does not shrink the KV bytes; its 2.313 is not a TQ
  speed result. 4-bit is the safe target; 3-bit has only a 17k gate.
- TQ MSE cosine (CPU): 4-bit 0.9954, 3-bit 0.9828.
- MTP head is off above its 16k layout cap. At 130k, a `qwen3.8-mtp:27b` request
  runs **lookup**, not MTP; the old stats line called it "MTP". The diagnostic
  engine now labels it `lookup` and counts `lookup_miss`.
- Same 8k summary prompt: lookup 229.3 s / 1.12 t/s / 251 declines vs DFlash2
  117.9 s / 2.17 t/s / 0 declines. Server **and request body** must both be
  `qwen3.8-dflash2:27b` for long-context free-form.
- The croft run (DFlash2, 8010 prompt, 2015 generated): accept 1.46, 1.87 t/s.
  `FLM_DFLASH_SELECTOR_TOPK=8` is always on; the low accept is task-specific,
  not a missing knob.

## Decisions

- **L=16 verified block: deferred.** q4 tiling compiles at L=16, but the full
  layer is blocked by rms residency (16 banks vs 12 reachable) and down's
  544 KiB x replay vs 512 KiB memtile. L=12 is the largest that fits; revisit
  only with a dataflow redesign.
- **TurboQuant AIE kernel: deferred.** 4-bit quality gate passes, but memory /
  slots are not constrained at 64 GB and no reliable speed win is measured.
  Prototype 4-bit first if the 8.2 GiB slot becomes a limit.
- **DFlash2 selector top_k=8: on.** +4–7% on free-form code prompts; output
  identical (verifier decides every token).
- **MTP head windowing: rejected for free-form.** 2.61/7 vs DFlash2 4.15/7.
- **Review mode (file in system): deferred** pending maintainer approval.
- **Edit coordinates:** turn-start snapshot per file; editor maps with
  `C_R`/`C_L`; overlap/stale rejected whole; same-position insertions ordered.
  This is frozen in `CROFT_EDIT_PROTOCOL.md` v1.

## Open items

1. Rebuild `flm`/`flm-real` so the completion `Time stamp` appears (source
   patch is `358e1cc3`; engine `.so` unaffected).
2. Install `bcol` xclbin + diagnostic engine on the host via
   `/home/opencode/patched/install_bcol_top8.sh`; run with
   `FLM_DFLASH_SELECTOR_TOPK=8`.
3. Croft: implement the protocol prompt (section 10 of
   `CROFT_EDIT_PROTOCOL.md`), the per-file snapshot map, and the history note
   for rejected fences. Review mode waits for maintainer approval.
4. DFlash acceptance 1.46 on the croft fence/review task has no config lever;
   a protocol-trained drafter is the real fix.
5. Prefix cache in the croft run covered only 1134/8006 tokens because the
   buffer was in `user`; review mode/file-in-system would cache the document.

## Environment / toolchain

- Kernel toolchain: `~/flm-toolchain` (pinned mlir-aie, Peano 22, Python 3.12);
  `xclbinutil` extracted at `/tmp/opencode/xrt/root`.
- Portable test tree: `/tmp/opencode/flmtest` (engine, xclbins, models).
- Delta kernel source: `flm-dev-kit/FLM_Xclbin/Qwen3_8/gate_delta_net_verify`.
- Engine source: `flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu`.
- Kernel build recipe and 100k numbers: `QWEN38_LONG_CONTEXT.md` §§4.5–4.12,
  §5.
- Protocol: `CROFT_EDIT_PROTOCOL.md` (v1, 531 lines).
- Host `/opt/fastflowlm` is read-only in this sandbox; install on the host.
