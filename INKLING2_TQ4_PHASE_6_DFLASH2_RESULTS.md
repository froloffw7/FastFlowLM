# Inkling2 TQ4 — Phase 6 (DFlash2 + TQ4 plane4): итоговый отчёт выполнения

Ветка: `tq4-inkling2`, базовый HEAD: `b9344709`.  
Выполнены шаги 1–4 из `INKLING2_TQ4_PHASE_6_DFLASH2.md`; `dflash2.xclbin` и
`verify_plane4.xclbin` не пересобирались (контракт tap-буферов `[8][4][2304] fp32`
не изменился).

## 1. Внесённые изменения

### 1.1 `inkling2_npu.cpp` — снятие блокировки DFlash2 на plane4

В `Impl::load_drafter()` (`flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu.cpp:760-763`)
удалён ранний `return` с предупреждением
`DFlash2 is not available with FLM_TQ4_PLANE4=1 ...`. Теперь при `inkling2_tq4::plane4()`
печатается информативный лог:

```
[FLM]  DFlash2 drafter with TQ4 plane4: verify_plane4.xclbin (caps=7)
```

и продолжается штатная загрузка `dflash2.xclbin` + `verify_plane4.xclbin`.
Проверка `FLM_DFLASH=0` осталась до этого места и работает как kill-switch;
`FLM_DISABLE_SPECULATION=1` по-прежнему загружает драфтер, но отключает спекуляцию.

### 1.2 `inkling2_fused.cpp` — split-submit на длинном plane4-контексте (HRX)

В `inkling2_fused::run_token()` (`inkling2_fused.cpp:820-866`) под `#if defined(FLM_USE_HRX)`
введён размер чанка:

```cpp
const int chunk = this->plane4() && this->pos >= 24576 ? std::min(this->chain, NAPP / 2) : this->chain;
```

При `plane4 && pos >= 24576` (и штатном `chain = NAPP = 48`) один токен выполняется
двумя последовательными `submit()`: приложения `0..23`, затем `24..47`. На XRT и на
коротком контексте поведение не изменено.

## 2. Статические гейты и артефакты

| Гейт / действие | Результат |
|---|---|
| HRX-сборка `FLM_USE_HRX=1 make clean && FLM_USE_HRX=1 make -j8 CXX=g++-15` | **OK** |
| XRT-компиляция `inkling2_npu.cpp` (`g++-15 -fsyntax-only`, XRT headers) | **OK** |
| XRT-компиляция `inkling2_fused.cpp` (`g++-15 -fsyntax-only`, XRT headers) | **OK** |
| `python3 .github/script/ci/devkit_check.py` | **`devkit_check: ok`** |
| `bash flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_m2_gate.sh` | **`M2 GATE: PASS`** (0 skipped; decode+verify M2, check_routes, ELF gate: 64 ELF, max `.text` 16384 B, max local 65024 B, caps 7/3 PASS) |
| `git diff --check` | **чисто** |
| `libinkling2_npu.so` | 1 989 128 B, MD5 `2ac060bf86f7ad2ea829212dee89e025`; обновлены `flm-dev-kit/FLM_DLL/build/lib/libinkling2_npu.so` и `~/0.17-tq4/lib/libinkling2_npu.so` (MD5 совпадают) |

MD5 xclbin/switches не менялись (`src/xclbins/Inkling-2-Mini-NPU2` и `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2`
совпадают):

| Артефакт | MD5 |
|---|---|
| `dflash2.xclbin` (539 115 B) | `2f24d03f156e475d8a02987a63fbb7bd` |
| `verify_plane4.xclbin` (525 389 B, caps=7) | `7e07552805f107bb84634eb0de4d1f19` |
| `decode_plane4.xclbin` (549 562 B) | `0999cfb2fae3cc296a022847062c51d8` |
| `lm_head.xclbin` (102 602 B) | `ab604a85c67c62efda6cabeb913c0eb8` |

Для живых прогонов локально отсутствовавший draft-пакет был скачан в
`~/models/models/Inkling-2-Mini-DFlash2-NPU2` (суммарно 452 816 069 B = запись каталога):

- `config.json` (1 338 B) — MD5 `7ba1827ad6acd45b2f7aaed85b341dff`
- `draft_vocab.txt` (417 051 B) — MD5 `f4aac2a28ee7c7c12ef158780cf382e3`
- `dflash_weight.q4nx` (452 397 680 B) — MD5 `b1e0772f5e3d6062a202fd7d55b8aad7`

## 3. Живые NPU-гейты G1–G7

Общие условия: `FLM_TQ4=1 FLM_TQ4_PLANE4=1 OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`,
`FLM_MODEL_PATH=~/models`, `FLM_CONFIG_PATH=src/model_list.json`,
`FLM_XCLBIN_PATH=~/0.17-tq4`, один процесс на NPU, после каждого прогона `CLEAN`.
Во всех штатных прогонах нет `[hrx][ERROR]`, `DEADLINE_EXCEEDED`, `WINDOW DID NOT COMPLETE`,
non-finite/retry, host-fallback.

### G1 — загрузка DFlash2 на plane4: **PASS**

Стартовый лог (`inkling-2-dflash2:mini`, `-c 65536`):

```
[FLM]  Draft package: /home/opencode/models/models/Inkling-2-Mini-DFlash2-NPU2
[FLM]  TQ4 plane4 KV cache active (8 global + 40 SWA layers, 1088 B/tok, 629 MiB, AVX-512<128>)
[inkling2]  decode on the NPU (.../decode_plane4.xclbin)
[inkling2]  lm_head on the NPU (.../lm_head.xclbin)
[FLM]  DFlash2 drafter with TQ4 plane4: verify_plane4.xclbin (caps=7)
[inkling2]  verify kernel caps 7 (ok)
[inkling2]  verify of 8 tokens on the NPU (.../verify_plane4.xclbin), host expert share c 8 r 3
[FLM]  DFlash2 drafter loaded from .../Inkling-2-Mini-DFlash2-NPU2 (65536-token draft head, .../dflash2.xclbin)
```

Предупреждение `DFlash2 is not available with FLM_TQ4_PLANE4=1` отсутствует.

### G2 — kill-switch и fail-safe: **PASS**

- `FLM_DFLASH=0`: лог `[FLM]  FLM_DFLASH=0 -- not loading the DFlash2 drafter`;
  DFlash не загружается, короткие ответы работают (скорость как у plane4 non-spec: `Paris` 12.22 tok/s).
- `FLM_DISABLE_SPECULATION=1`: драфтер загружен (`DFlash2 drafter loaded ...`), строки
  `DFlash acceptance length` нет, `Paris` — 11.60 tok/s (non-spec режим).
- `FLM_DFLASH_XCLBIN=/tmp/nonexistent-dflash2.xclbin`: явный warning
  `[WARNING]  inkling2: the DFlash2 drafter is not loaded (no /tmp/nonexistent-dflash2.xclbin): decoding one token at a time`,
  `Paris` отвечает корректно (11.76 tok/s), без падения.

### G3 / G5 — короткий A/B: **G3 PASS (с оговоркой), G5 PASS на math/chat, FAIL на prime**

Промпты, greedy (`temperature=0`, `reasoning_effort=none`), `max_tokens=220` (prime
дополнительно проверен с `max_tokens=400`). Baseline — `inkling-2-dflash2:mini` с `FLM_DFLASH=0`,
bf16-контроль — те же промпты с `FLM_TQ4=0 FLM_TQ4_PLANE4=0`.

| Промпт | Ответ DFlash2 plane4 | Ответ baseline plane4 | AL plane4 | Hit rate | AL bf16 | Hit bf16 | DFlash tok/s | Baseline tok/s | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `What is 17*23?` | `17 × 23 = 391` | `391` | 5.56 | 79.4% | 5.56 | 79.4% | 18.54 | 11.55 | **1.61×** |
| `What is the capital of France?` | `Paris.` | `Paris.` | 5.11 | 73.0% | 5.11 | 73.0% | 15.66 | 12.22 | **1.28×** |
| `Spell the word banana backwards` | `ananab` | `ananab` | 5.13 | 73.3% | 4.78 | 68.2% | 16.17 | 11.77 | **1.37×** |
| `Write a Python function that checks whether a number is prime.` (`max_tokens=220`) | обрезан лимитом (как и baseline) | обрезан лимитом | 4.20 | 60.2% | 4.26 | 60.8% | 10.79 | 11.38 | **0.95×** |
| тот же prime, `max_tokens=400` | полная валидная `is_prime` | полная валидная `is_prime` | 4.28 | 61.2% | — | — | 11.49 | 11.19 | **1.03×** |

- **G3:** ответы семантически корректны; `ananab` и `Paris.` совпадают с baseline
  по `content`. На math `content` отличается только форматированием
  (`17 × 23 = 391` против `391`) из-за near-tie в reasoning — обе формулировки верны.
  На prime при 220 токенах оба ответа обрезаются по лимиту; при 400 токенах оба
  возвращают полный валидный Python `is_prime` (проверено `compile`/exec и тестами
  на `-3,0,1,2,3,4,5,9,17,25,29,49,97,100`: все проходят). U+FFFD/мусора/обрывов нет.
  AL_plane4 = 4.20–5.56 ≥ 3.0 и ≥ 0.90× AL_bf16 на всех short-промптах;
  hit rate соизмерим с bf16. В логах есть `DFlash acceptance length: ...`; `declined=0`
  (в строке статистики нет `declined`), host-verify/restarts отсутствуют.
- **G5:** math/chat/banana проходят порог (≥1.20× на math, ≥1.0× на chat, banana 1.37×).
  **Code-промпт `is_prime` не проходит целевой порог ≥1.20×** (1.03× при 400 токенах,
  0.95× при 220), при этом остаётся на уровне baseline (~11.2–11.5 tok/s).

### G4 / G6 — длинный A/B (`prompt_tokens = 8907`, `--reps 740`, `max_tokens = 128`): **G4 PASS, G6 FAIL (регрессия скорости — блокер)**

| Метрика (prompt 8907, generated 128) | plane4 non-spec (`FLM_DFLASH=0`) | plane4 DFlash2 | bf16 non-spec (`FLM_TQ4=0`) | bf16 DFlash2 |
|---|---:|---:|---:|---:|
| `prefill_duration_ttft`, s | 18.595 | 19.380 | 21.671 | 29.831 |
| `decoding_duration`, s | 21.359 | **58.755** | 11.464 | 9.787 |
| **`decoding_speed_tps`** | **5.9928** | **2.1786** | **11.1649** | **13.0791** |
| `DFlash acceptance length` | — | 3.38 | — | 3.54 |
| `hit rate` | — | 49.7% | — | 50.8% |
| Speedup DFlash / non-spec | — | **0.364× (регрессия)** | — | 1.171× |

- AL_plane4 / AL_bf16 = 3.38 / 3.54 = **0.955 ≥ 0.90** — критерий acceptance length пройден.
- **G6 по скорости FAIL:** против цели ≥1.05× (и даже ≥1.0×) получено 0.364×;
  `decoding_duration` вырос с 21.36 до 58.76 с. Это подтверждает регрессию-блокер.
- G4 корректность: отдельный эквивалентный long-needle (`prompt_tokens = 8912`,
  тот же filler ×740 + `The secret word is KIWI-7391.`) на plane4 DFlash2 дал
  `content = 'KIWI-7391'` (AL 4.21, hit 60.2%, 2.58 tok/s) — совпадает с baseline
  plane4 `KIWI-7391` (6.07 tok/s). На исходном long-промпте `List the integers...`
  оба варианта с `max_tokens=128` завершились `finish length`, упираясь в reasoning-лимит,
  без ошибок HRX/rollback; `cold restarts=0`, `declined=0`, процесс `CLEAN`.

#### Фазы спекуляции на длинном контексте

Серверный замер с `INKLING2_V8_TIME=1` (ctx 8907, 16 токенов) показывает, что
почти всё время цикла — NPU-проверка `verify_plane4`:

- `v8 time: ... total 2009.7 ms` (apps 1982.6: device 1900.5, build 19.3, create 35.2,
  sync 0.6, ctrl 8.8, post 2.2, 121 runs); `lmh8 23.2 ms`; host share ~75–90 ms.
- Интерактивный `/status` на длинном промпте (36 циклов, 126 токенов, дефолтный
  reasoning): `Draft` 876.3 ms (1.2%, 24.34 ms/pass), `Verify` 72060.6 ms (**98.1%**,
  2001.68 ms/verify), `Extend` 119.9 ms (0.2%), `Commit` 402.8 ms (0.5%),
  `Cycle total` 2040.5 ms/cycle (583.0 ms/token), `Prime` 308.4 ms (заряжен в prefill).
  Cold restarts/declined отсутствуют.

Причина регрессии — не host 8-row `lm_head` (~23 ms из ~2000 ms), а сам
NPU-verify `verify_plane4` (~1.9–2.0 с на 8 строк при ctx 8907). В
`verify_layer_plane4/kernel/attn_scores.hpp` (`qk_dot_p4`) и `kernel/glue.hpp`
(`attn_tail_p4`) декодирование 4-битных кодов всё ещё использует `decode8` с
повторным декодированием на голову/блок размерности, тогда как `decode_layer_plane4`
в Phase 5/HEAD уже оптимизирован (`decode16`, переиспользование ключа/`ps`).
Это объясняет, почему bf16 DFlash2 на том же промпте даёт 13.08 против 11.16 tok/s
(1.17×), а plane4 — 2.18 против 5.99 tok/s (0.36×).

#### Память (long, `VmRSS` / `RssAnon`, kB)

| Прогон | `VmRSS` start → max | `RssAnon` start → max |
|---|---:|---:|
| plane4 non-spec | 16 352 124 → 18 316 672 kB (17.43 GiB) | 998 812 → 2 957 140 kB |
| plane4 DFlash2 | 17 032 400 → 19 040 324 kB (18.16 GiB) | 1 437 968 → 3 571 316 kB |

Прирост DFlash2 относительно non-spec: `VmRSS` max **+723 652 kB (~707 MiB)**,
`RssAnon` max **+614 176 kB (~600 MiB)**; до запроса разница `VmRSS` +680 276 kB (~664 MiB).
Это меньше ориентира ~1.5 GiB из плана (фактический дополнительный расход ~0.6–0.7 GiB).

### G7 — контроль 42k+ без `DEADLINE_EXCEEDED`: **PASS**

`FLM_DFLASH=0`, `inkling-2:mini`, `-c 65536`, промпт `reps=3520` (filler ×3520 +
`List the integers...`), `max_tokens=16`:

- `prompt_tokens = 42267`, prefill 98.469 s (429.24 tok/s), generated 16 токенов,
  decode 5.646 s (2.83 tok/s), `kv 42282/65536`, `finish length`.
- Во всех 16 `INKLING2_DECODE_TIME`-строках `nrun=2` (например, `pos=42267 nrun=2
  ... wait=366.884 ms`), то есть split-submit `0..23` + `24..47` для `pos >= 24576`
  реально сработал дважды на токен.
- Нет `DEADLINE_EXCEEDED`, `[hrx][ERROR]`, timeout/retry; после прогона `CLEAN`.

## 4. Итог

- **Реализовано и проверено:** снятие искусственной блокировки DFlash2 на plane4
  (`G1`), kill-switch/fail-safe (`G2`), split-submit для длинного HRX plane4 decode
  (`G7`), короткая корректность (`G3`), длинная корректность/needle (`G4`), статические
  гейты и сборка — зелёные.
- **Блокирующие результаты:** `G6` — DFlash2 plane4 на длинном контексте даёт
  0.364× baseline (2.18 против 5.99 tok/s); `G5` — `is_prime` даёт 1.03× (<1.20×)
  при прохождении math/chat/banana. Причина — не оптимизированный под batched-verify
  `verify_layer_plane4` (98% времени цикла — verify), а не host `lm_head`.
- Для закрытия G5/G6 требуется отдельная оптимизация `verify_layer_plane4`
  (аналог Phase 5-оптимизации `decode_layer_plane4`: `decode16`, переиспользование
  декодированного ключа по трём головам, вынос `ps` из цикла по размерности;
  с контролем ELF-бюджета `.text <= 16384`, `local <= 65536`). В рамках данного
  задания изменения в ядро `verify_layer_plane4` не вносились; пороги гейтов не
  ослаблялись.

## 5. Логи прогонов

- `/tmp/opencode/p6_p6_dflash_short.log` (G1/G3/G5 short DFlash2 plane4)
- `/tmp/opencode/p6_p6_nospec_short.log` (short baseline plane4, `FLM_DFLASH=0`)
- `/tmp/opencode/p6_p6_dflash_bf16_short.log` (bf16 AL-контроль)
- `/tmp/opencode/p6_p6_dflash_prime400.log`, `/tmp/opencode/p6_p6_nospec_prime400.log`
- `/tmp/opencode/p6_p6_dflash_long.log`, `/tmp/opencode/p6_p6_nospec_long.log`
- `/tmp/opencode/p6_p6_dflash_bf16_long.log`, `/tmp/opencode/p6_p6_nospec_bf16_long.log`
- `/tmp/opencode/p6_p6_dflash_long_v8.log` (v8 timing разложение)
- `/tmp/opencode/p6_p6_dflash_needle.log`, `/tmp/opencode/p6_p6_nospec_needle.log`
- `/tmp/opencode/p6_p6_disablespec_short.log`, `/tmp/opencode/p6_p6_badxclbin_short.log`
- `/tmp/opencode/p6_p6_g7_nospec_42k.log`
- `/tmp/opencode/p6_interactive_long_dflash.log` (`/status` phase breakdown)
- `/tmp/opencode/p6_*.json` (ответы, usage и семпл памяти)
