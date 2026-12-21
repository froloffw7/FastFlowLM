# Inkling2 TQ4 plane4 — Phase 6B: оптимизация `verify_layer_plane4` и закрытие G5/G6

Ветка: `tq4-inkling2` (база `6491d7a0`).  
Цель: ускорить batched `verify(8)` на длинном контексте за счёт `decode16` и выноса декодирования/rms/`ps` из циклов GQA 3:1 и по `d`, закрыть гейты **G5 / G6** для `DFlash2 + plane4`.

## 1. Изменения в ядре

Изменены файлы `flm-dev-kit/FLM_Xclbin/Inkling2/verify_layer_plane4/`:

| Файл | Изменение |
|---|---|
| `kernel/tq4_aie.h` | `decode8` (4 байта → 8 центроидов) заменён на `decode16` (8 байт → 16 центроидов) через `flm::tq4::cb_pair_table CB_PAIR` (как в `decode_layer_plane4`). Добавлены `P4_COL_CODE_BYTES`, `P4_HEAD_RMS_BYTES`, `P4_SLOT_STRIDE_BYTES`, `p4_code_off()`, `p4_rms_off()`. `struct alignas(64) sign_scale_table` / `SIGN_SCALE` сохранены. |
| `kernel/attn_scores.hpp` | `qk_dot_p4` переведён на 32-мерные чанки (`d += 32`, два `decode16` на шаг). Ключ декодируется и масштабируется `rms` один раз на запись и переиспользуется для 3 query-голов GQA 3:1 (три 32-ланных аккумулятора `acc0..acc2`, hi+lo половины `q`). `rms` считается один раз на запись как bf16-скаляр. |
| `kernel/glue.hpp` | `attn_tail_p4` переведён на `decode16` (32-мерные блоки) и предвычисление `ps = pp * rv` вне цикла по `d`. Добавлен `decode_v_p4`: V-чанк половины юнита декодируется один раз в bf16-скретч `a + X_RB` (свободен до записи O) для всех 4 строк; `attn_tail_p4` читает готовые bf16-строки V. Все горячие функции — `noinline, minsize`, циклы — `#pragma clang loop unroll(disable)`. |
| `iron/verify_aie.py` | `STACK` для stream-core снижен `5120 → 4608 B` (фактический кадр `decode_core` < 1 KiB): это освобождает 512 B в 64 KiB DM-окне row 3, чтобы 1 KiB таблица `CB_PAIR` поместилась в `.data` и `local <= 65536 B`. |

`SIGN_SCALE` в собранных ELF: адрес `0x7e180` во всех 8 ELF `core_X_2.elf`, `0x7e180 % 64 == 0`.

## 2. Статические гейты и бюджет ELF

Сборка: `Inkling2/verify_switches_plane4/build.sh build/xclbins` (toolchain `~/flm-toolchain/mlir-aie`, `~/flm-toolchain/peano/llvm-aie`, `xclbinutil` из `/tmp/opencode/xrt/root/usr/bin`).

| Проверка | Результат |
|---|---|
| `verify_layer_plane4` ELF (32 шт.) | max `.text` = **16 112 B** (`<= 16 384`), max local = **65 504 B** (`<= 65 536`): `core_X_2` 16112/59344 (8), `core_X_3` 16080/65504 (8), `core_1..7_4` 16080/65504 (7), `core_0_4` 13200/64484 (1), `core_0_5` 15632/12060 (1), `core_1..7_5` 13216/54144 (7) |
| `decode_layer_plane4` ELF (32 шт., не изменялся) | max `.text` 16 384 B, max local 63 104 B |
| `inkling2_plane4_elf_gate.py` (decode + verify) | `64 ELF(s), 0 skipped; max .text 16384 B, max local 65504 B` → **PASS** |
| `inkling2_plane4_m2_gate.sh` | `M2 GATE: PASS (plane4 decode + verify, 0 skipped step(s))`; caps `verify_plane4.xclbin=7`, `verify.xclbin=3` |
| `check_routes.py` | `check_routes: OK (9 packet flows, 32 circuit flows)` |
| `python3 .github/script/ci/devkit_check.py` | `devkit_check: ok` |

Артефакты скопированы в `src/xclbins/Inkling-2-Mini-NPU2/` и `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/`:

| Файл | Размер | MD5 |
|---|---:|---|
| `verify_plane4.xclbin` | 554 157 B | `42136273e569a3bfdb756243dadf2fcd` |
| `inkling2_verify_plane4.switches` | 677 770 B | `11fa6bbca7b35657c8d162a2dc2b417e` |

(до Phase 6B было `7e07552805f107bb84634eb0de4d1f19` / `841024d5441c...`; MD5 в `src/xclbins` и `~/0.17-tq4` совпадают).

## 3. Живые NPU-гейты

Все прогоны: `FLM_TQ4=1 FLM_TQ4_PLANE4=1`, `INKLING2_V8_TIME=1`, один NPU-инстанс, `CLEAN` после каждого запуска; ошибок `ERROR/DEADLINE/WINDOW DID NOT COMPLETE` нет.

### G5 — скорость short (4 промпта, greedy, `max_tokens=220`)

| Промпт | plane4 non-spec (`FLM_DFLASH=0`), tok/s | plane4 DFlash2, tok/s | Ускорение | Ответ | AL / hit rate |
|---|---:|---:|---:|---|---|
| `What is 17*23?` | 11.436 | **20.587** | **1.80×** | `17 × 23 = 391` | 5.56 / 79.4% |
| `What is the capital of France?` | 12.157 | **16.812** | **1.38×** | `Paris.` | 5.06 / 72.2% |
| `Spell the word banana backwards` | 11.564 | **18.066** | **1.56×** | `ananab` | 4.95 / 70.7% |
| `Write a Python function ... prime` | 11.416 | **14.201** | **1.24×** | валидный Python (`is_prime`) | 4.36 / 62.4% |

Критерий G5: short code/math **≥ 1.20×** к plane4 non-spec — выполнен на всех 4 промптах (ранее `is_prime` был 0.95×).  
AL относительно bf16-контроля: 5.56/5.56=1.00, 5.06/5.11=0.99, 4.95/4.78=1.04, 4.36/4.26=1.02 — все **≥ 0.90×**.

### G6 — скорость long (`prompt_tokens = 8907`, `--reps 740`, `max_tokens = 128`)

| Режим | `decoding_speed_tps` | `decoding_duration` | `verify(8)` на вызов | AL / hit |
|---|---:|---:|---:|---|
| plane4 DFlash2 до Phase 6B (Phase 6) | 2.1786 | 58.755 s | ~2001 ms (v8 total ~2009.7 ms) | 3.38 / — |
| plane4 DFlash2 после Phase 6B | **6.6762** | **19.173 s** | **663.9 ms** (median n=28; min 640.9, max 685.3) | 3.54 / 51.0% |
| plane4 non-spec (baseline, этот билд) | 6.0325 | 21.218 s | — | — |
| bf16 DFlash2 контроль (Phase 6) | 13.079 | — | — | 3.54 / 50.8% |

- Снижение времени `verify(8)`: **2001 → 663.9 ms = 3.01×** (ускорение).
- Итог: **6.676 / 6.033 = 1.107×** к plane4 non-spec (цель G6 ≥ 1.05×), `decoding_duration` 19.17 s против 21.22 s.
- AL_plane4 = 3.54 = AL_bf16 = 3.54 (**≥ 0.90×**), `declined/restarts = 0`, `host_verifies = 0`.
- v8 breakdown (медианный вызов): `[A 24×0.503] [PROJ|ATTN|OPROJ|F 24×9.391 = 38.5%] [A|PROJ|ATTN|OPROJ|F 24×10.146 = 41.6%] [Z 1×0.625] [HR 48×2.164 = 17.7%]`.
- Память: `VmRSS` max 19.22 GB (baseline 18.31 GB, +0.91 GB), `RssAnon` max 3.60 GB (baseline 2.95 GB, +0.65 GB).

### G6 — needle `KIWI-7391` (`--reps 740`, `max_tokens=128`)

- Ответ: **`KIWI-7391`** (точно, без мусора).
- AL 4.21, hit rate 60.2%, `decoding_speed_tps` **7.560**, `decoding_duration` 12.963 s, `verify(8)` median **657.5 ms** (min 647.3, max 679.7, n=19), процесс `CLEAN`.

## 4. Итог

- **G5: PASS** (все 4 short-промпта ≥ 1.20× к plane4 non-spec, качество корректное).
- **G6: PASS** (6.676 tok/s vs 6.033 tok/s baseline = 1.107×, verify(8) ускорен в 3.01× с 2001 мс до 663.9 мс, AL 3.54 = bf16-контроль, needle отвечает `KIWI-7391`).
- Статические гейты: ELF gate PASS, M2 GATE PASS, `devkit_check: ok`.
