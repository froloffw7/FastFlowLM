# Inkling2 TQ4 plane4 — Phase 5A report (XRT -> HRX port of decode/verify)

Ветка: `tq4-inkling2`. Цель Phase 5A: портировать `inkling2_fused` (NPU decode) и
`inkling2_verify8` (NPU batched verify) на HRX (`FLM_USE_HRX=1`), включить
`decode_plane4.xclbin` / `verify_plane4.xclbin` (и базовые `decode.xclbin` /
`verify.xclbin`), снять нагрузку с 16 CPU-ядер при генерации на Linux и пройти
живые гейты G1–G8.

## 1. Итог

- HRX-порт `inkling2_fused` и `inkling2_verify8` собран и работает:
  plane4 NPU decode — `11.02–11.48 tok/s` (против `8.02–8.05 tok/s` на host
  decode до Phase 5A), base bf16 NPU decode — `11.53–11.97 tok/s`
  (против `7.97 tok/s`), процесс использует `2.15–2.91` CPU-ядра вместо
  `6.75–6.80` (нет насыщения 16 ядер).
- Plane4 decode загружает `decode_plane4.xclbin`, bf16 decode —
  `decode.xclbin`; `lm_head` остаётся на host (`switches` на HRX не нужны).
  Plane4 fail-closed при отсутствии `decode_plane4.xclbin` /
  `verify_plane4.xclbin` (ошибка с именем файла).
- Verify8 (8 строк + `commit(keep)` + rollback) проходит на HRX без
  `DEADLINE_EXCEEDED` / `hrx_stream_wait` / hang: bf16 `spec_run` — полный
  **PASS**; plane4 same-state rollback — **R0 bit-identical ok**, R3 в noise
  class; verify8 работает и на высоком контексте (`393216` plane4, `130944`
  bf16).
- Длинный needle/split-prefill (`136232` токена, `-c 393216`) вернул
  `KIWI-7391`; 34 чанка prefill прошли без ошибок HRX.
- Все статические гейты зелёные: HRX clean build, XRT-компиляция 4 объектов
  `g++-15` с XRT headers, `devkit_check.py` (`ok`), `git diff --check`.

## 2. Внесённые изменения

### 2.1 Общие HRX-обёртки и сериализация потока

- `flm-dev-kit/FLM_DLL/include/hrx_cpp/hrx_cpp.hpp`:
  - добавлен процессный рекурсивный `hrx::stream_mu()` (один глобальный HRX
    stream на процесс);
  - под ним сериализованы аллокация/освобождение HRX BO
    (`hrx::ext::bo` ctor, `hrx::bo` dtor), `run::record/start/wait`,
    `runlist::execute/wait`.
- `flm-dev-kit/FLM_DLL/include/buffer.hpp`:
  - HRX `buffer::device_address()` — `hrx_buffer_get_device_ptr` +
    `0x80000000ull` (POC 1);
  - XRT `buffer::device_address()` — `xrt::bo::address() + 0x80000000ull`.
- `flm-dev-kit/FLM_DLL/include/npu_utils/npu_utils.hpp`:
  - `npu_app::_setup_kernel`, `acquire`-путь, `run_for_state`, `safe_run`,
    `create_run` в HRX-ветке под `hrx::stream_mu()`.
- `inkling2_prefill.hpp/.cpp`:
  - на HRX `npu_mu` — это тот же `hrx::stream_mu()` (тип
    `inkling2_npu_mutex = std::recursive_mutex`); на XRT остался `std::mutex`;
  - `reserve()` держит `npu_mu -> alloc_mu` (порядок блокировок сохранён);
  - expert-путь на HRX сериализован (`serial = true`), окна
    `create_run + start + wait` и `wait()` защищены `stream_mu`;
  - attention/attn_in/attn_out уже используют общий `npu_mu`.

### 2.2 `inkling2_fused` (NPU decode)

- Снят внешний `#if !defined(FLM_USE_HRX)`; XRT-only `runlist`/switches
  (`start_window`, `enable_lm_head` XRT-ветка, `lmh`) остались под XRT.
- `xrt::run` -> `flm_rt::run`, `wait_run` — HRX-ветка через `run.wait()`;
  `bo().sync(...)` заменён на `sync_range_to_device_exact` /
  `sync_range_from_device_exact` (в per-token пути только exact range-sync);
  `bo().address() + 0x80000000` -> `device_address()`.
- Обязательный фикс `OP_ATTN`: выход консолидирован в **6 S2MM BD на голову**
  (вместо 7): pad `94` + O `192` объединены в один линейный BD на `286` слов
  с адресом `o_at - 94*4`; в `io` зарезервированы зазоры 512 B перед каждым O
  (`O_FIRST=512`, `O_STEP=1536`, `OHU=O_FIRST+4*O_STEP=6656`), число ожиданий
  S2MM уменьшено до 6.
- O-projection на HRX собирает вход 3 BD: header `128 B`, strided gather
  `4 x 768 B` (stride `O_STEP`), padding `1536 B` из `P4_SINK`.
- `BO_MAX` runtime-dependent: HRX `3 GiB - 1 MiB` (после 1 MiB padding shim),
  XRT `2040 MiB`; `BF16_XRT_MAX_CONTEXT` проверяется `static_assert` по
  `BO_MAX_XRT`.
- На HRX `pipe = false` (создание следующего run во время активного запрещено;
  `run_token_pipe` защищён `stream_mu`, но не используется).
- `enable_lm_head` на HRX возвращает `false`; `lm_on_npu()`/`logits()`
  stub-реализации для HRX.
- `tools/inkling2_fused_probe.cpp` обновлён под новую O-раскладку.

### 2.3 `inkling2_verify8` (NPU batched verify)

- Снят внешний `#if !defined(FLM_USE_HRX)`, XRT ELF writer оставлен под XRT;
  `prep_t::run` -> `flm_rt::run`, `wait_run` — HRX `wait()`, exact range-sync
  во всех путях (begin/prepare/submit/run_seg/check_ring/snapshot/commit),
  `bo().address() + 0x80000000` -> `device_address()`.
- Все операции с `stream_mu`: `begin`, `submit`, `prepare`, `run_seg`,
  `snapshot`, `commit`, `check_ring`.
- `CHUNK` для plane4 (`add_attn_p4`) снижен с `11` до `6` S2MM BD на голову
  (иначе HRX `DEADLINE_EXCEEDED`).
- Chained prepare (`if (this->chain)`) отключён на HRX (`#if !defined(FLM_USE_HRX)`):
  создание/prepare следующего run во время активного вызывало
  `DEADLINE_EXCEEDED`.
- `caps`: `verify_plane4.xclbin` — `7` (с обязательным `has_plane4`),
  `verify.xclbin` — `3`; проверка и fail-closed в `inkling2_npu.cpp`.

### 2.4 `inkling2_npu.cpp`

- Сняты HRX-guards с `make_fused`, `decode_npu`, `recover_npu`, `make_v8`,
  `verify_npu`, `verify_block`, `rollback_block`, `load_drafter`,
  `speculate_cycle`, `forward`, `get_current_context_length`.
- На HRX загружаются standalone `decode_plane4.xclbin`/`verify_plane4.xclbin`
  (plane4, fail-closed при отсутствии файла) или `decode.xclbin`/`verify.xclbin`
  без `.switches`; в логе явно печатаются выбранные xclbin и
  `lm_head on the host (HRX Phase 5A: switches not used)`.
- Для verify8 на HRX 8-строчный `lm_head` выполняется на host (batched
  `lm_head_raw` + `SOFTCAP*tanh`), без `lmh8`.
- Caps verify проверяются до запуска (`7` plane4 / `3` bf16).

### 2.5 Критический фикс plane4 xclbin

В `flm-dev-kit/FLM_Xclbin/Inkling2/verify_layer_plane4/kernel/tq4_aie.h` и
`decode_layer_plane4/kernel/tq4_aie.h` `struct sign_scale_table` не был
выровнен: `.data` размещался по адресу `0x7e150` (`mod 64 = 16`), а
`aie::load_v<16>(SIGN_SCALE.v + c)` генерирует `vlda`. Исправлено на
`struct alignas(64) sign_scale_table`; xclbins/switches пересобраны и обновлены.
Это устранило неверные O/PV в plane4 verify8.

## 3. Артефакты и статические гейты

| Гейт | Результат |
|---|---|
| HRX clean build (`FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15`) | **OK** |
| XRT-компиляция `make`-объектов `inkling2_fused.cpp`, `inkling2_verify8.cpp`, `inkling2_npu.cpp`, `inkling2_prefill.cpp` (`g++-15` + XRT headers) | **OK (4/4)** |
| `python3 .github/script/ci/devkit_check.py` | **`devkit_check: ok`** (215 units, 272 artifacts, 70 models, 445 shipped kernels) |
| `git diff --check` | **чисто** |
| `libinkling2_npu.so` | 1 946 352 B, MD5 `fada966fd40981221a8d75eede59780b`; обновлён `flm-dev-kit/FLM_DLL/build/lib/libinkling2_npu.so` и `~/0.17-tq4/lib/libinkling2_npu.so` |
| `verify_plane4.xclbin` | MD5 `7e07552805f107bb84634eb0de4d1f19`, caps `7` |
| `decode_plane4.xclbin` | MD5 `a49a62bbf2fc0ec497f21ac24545c4e8` |
| `inkling2_verify_plane4.switches` | MD5 `841024d5441c892e8d46f38f5704c94f` |
| `inkling2_decode_plane4.switches` | MD5 `330aa3726cb1963cf316e71835b63d7f` |

Обновлённые plane4 xclbins/switches лежат в
`src/xclbins/Inkling-2-Mini-NPU2/` и `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/`
(MD5 совпадают).

## 4. Живые NPU-гейты

Запуски: один NPU-инстанс за раз, `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`,
`cwd=~/0.17-tq4`, `FLM_XCLBIN_PATH=~/0.17-tq4`; `FLM_TQ4=1 FLM_TQ4_PLANE4=1`
для plane4, `FLM_TQ4=0` для bf16. Во всех финальных логах нет
`[hrx][ERROR]`, `DEADLINE_EXCEEDED`, `WINDOW DID NOT COMPLETE`, suspect/retry,
leftover-процессов.

### 4.1 G1–G8

| Гейт | Результат | Детали |
|---|---|---|
| **G1. Загрузка plane4** | **PASS** | Логи: `decode_plane4.xclbin`, `lm_head on the host (HRX Phase 5A: switches not used)`; verify: `verify kernel caps 7 (ok)` и `verify of 8 tokens on the NPU (...verify_plane4.xclbin)`. Fail-closed проверен: при отсутствии `decode_plane4.xclbin` / `verify_plane4.xclbin` — `std::runtime_error` с полным путём файла, не host fallback. |
| **G2. Загрузка bf16** | **PASS** | `decode.xclbin` + `verify.xclbin`; verify caps `3`; контекст `130944` загружается без `BO_MAX` ошибки/клэмпа (`decode on the NPU`, `Model loaded in 7.71 s`). |
| **G3. Decode correctness** | **PASS** | plane4 `17*23` -> `'391'`, `Paris` -> `'Paris'`; bf16 `17*23` -> `'391'`, `Paris` -> `'Paris'`; `decoding_speed_tps` см. 4.2. |
| **G4. Verify8 correctness** | **PASS с оговоркой** | bf16 `spec_run`: `V` argmax 8/8, max `|diff|` 1.655, R0 bit-identical, R3 noise class, R8 ok. Plane4 same-state rollback test: R0 bit-identical ok, R3 noise class (worst logit diff 0.989, taps kept/cut ok, max tap diff 5.165) на ctx 8192 и 393216; bf16 same-state: R0 bit-identical, R3 noise class (worst logit diff 0.868) на ctx 8192 и 130944. `verify(8)` ~0.49–0.74 s, без timeout. Строгие проверки plane4 `spec_run` через `restore()` (V/R0 против исходного состояния) отличаются из-за lossy bf16 wire-format checkpoint (см. §5). |
| **G5. Serialization stress** | **PASS** | 34-чанковый split-prefill needle `136232` токенов на `-c 393216`: `KIWI-7391`, `match=True`, prefill `499.475 s` (`272.75 tok/s`), decode 98 токенов, `CLEAN`, без `hrx_stream_wait`/hung. Серия verify/rollback/повторных verify (`spec_run`, `v8_roll_test`, probe app0) на plane4/bf16 без ошибок. |
| **G6. High context / memory** | **PASS** | plane4 `-c 393216`: `TQ4 plane4 KV cache active (8 global + 40 SWA layers, 1088 B/tok, 3349 MiB)`, `Model loaded in 6.82 s`, decode `'391'`; verify8 на ctx `393216` ok. bf16 `-c 130944`: загрузка без ошибок, decode `'391'`/`'Paris'`, verify8 на ctx `130944` ok. |
| **G7. Switches** | **N/A (Phase 5A)** | На HRX switches не загружаются; `lm_head` на host (`enable_lm_head` возвращает `false`, `lmh8` отключён). Пересобранные `.switches` приложены для XRT-совместимости изменённых xclbins. |
| **G8. Performance** | **PASS** | см. 4.2: ~1.37–1.45× быстрее host decode, CPU 6.75–6.80 -> 2.15–2.91 ядра. |

### 4.2 Скорость и нагрузка CPU: до/после

До Phase 5A (HRX, decode на host):

| Конфигурация | Запрос | `decoding_speed_tps` | CPU процесса |
|---|---|---:|---:|
| plane4, `-c 65536` | `17*23` (`391`) | 8.021 | 6.74 ядра |
| plane4, `-c 65536` | `Paris` | 8.051 | 6.80 ядра |
| bf16, `-c 65536` | `17*23` (`391`) | 7.973 | 6.75 ядра |

После Phase 5A (HRX, decode на NPU):

| Конфигурация | Контекст / xclbin | Запрос | `decoding_speed_tps` | CPU процесса | `Model loaded` |
|---|---|---|---:|---:|---:|
| plane4 | `-c 65536`, `decode_plane4.xclbin` | `17*23` (`391`) | **11.023** | **2.15 ядра** | 5.48 s |
| plane4 | `-c 65536`, `decode_plane4.xclbin` | `Paris` (`Paris`) | **11.479** | **2.72 ядра** | 5.48 s |
| bf16 | `-c 130944`, `decode.xclbin` | `17*23` (`391`) | **11.530** | **2.42 ядра** | 7.71 s |
| bf16 | `-c 130944`, `decode.xclbin` | `Paris` (`Paris`) | **11.971** | **2.91 ядра** | 7.71 s |
| plane4 | `-c 393216`, `decode_plane4.xclbin` | `17*23` (`391`) | **10.875** | **2.20 ядра** | 6.82 s |

Итог: ускорение decode ~**1.37–1.45×**, загрузка CPU процесса снижена с
~6.75–6.80 до ~2.15–2.91 ядра (в ~2.3–3.1×), 16 ядер больше не насыщаются.
KV plane4: `629 MiB` на 65k и `3349 MiB` на 393216 (8 global + 40 SWA,
1088 B/tok); bf16 130944 загружается без clamp.

### 4.3 Verify8 / rollback / probe

- `inkling2_spec_run` bf16 (`/tmp/opencode/p5_spec_serial_bf16.log`):
  `verify kernel caps 3 (ok)`, `verify(8) 0.49 s`,
  `V sequential 0.68 s; logits bf16-exact 0/8 rows, max |diff| 1.655, argmax equal 8/8`,
  `R3 rollback(3): taps kept/cut ok, overlapping rows in the noise class`,
  `R0 rollback(0): position ok, rows bit-identical ok`,
  `R8 rollback(8) then next block == no rollback: ok`.
- `inkling2_spec_run` plane4 (`/tmp/opencode/p5_spec_serial_p4.log`):
  `verify kernel caps 7 (ok)`, `verify(8) 0.58 s`, без timeout;
  `R3` noise class, `R8` ok; `V` argmax 7/8 (`max |diff|` 2.03; row 1 —
  near-tie: forward top2 gap 0.25), `R0` против `v1` DIFFER (lossy checkpoint
  restore, см. §5).
- Same-state HRX roll test (`/tmp/opencode/v8_roll_test.cpp`, без checkpoint
  restore):
  - plane4 ctx 8192: `SAME R0 ... rows bit-identical ok`, `SAME R3 ... noise
    class ... (worst logit diff 0.9892, tap diff 5.165)`;
  - plane4 ctx 393216: load 6.00 s, `verify(8) 0.60 s`, R0 bit-identical ok,
    R3 noise class (0.9892);
  - bf16 ctx 130944: load 6.46 s, `verify(8) 0.74 s`, R0 bit-identical ok,
    R3 noise class (0.8678).
- `hrx_v8_probe0` app0 (`ST_ALL`, 8 rows):
  - plane4: PASS; `q 3.28e-2, k 2.92e-2, o 8.66e-2, y 8.90e-2, res 6.99e-2,
    xf 7.37e-2, xfhi 7.37e-2, sel 60/64, nu 40`, 160.5 ms (первый запуск);
  - bf16: PASS; `q 2.27e-2, k 1.85e-2, o 2.33e-2, y 5.85e-2, res 5.81e-2,
    xf 5.41e-2, xfhi 5.42e-2, sel 61/64, nu 37`, 24.3 ms.

### 4.4 Длинный контекст / needle

`/tmp/opencode/p3_needle.py --reps 11350 --ctx 393216 --max-tokens 200`
(`/tmp/opencode/p3_needle_p4_11350.log`, `/tmp/opencode/p5_final_needle_136k_run.log`):

- prompt `136232` токена (34 чанка prefill: 33 x 4096 + 1064);
- ответ `KIWI-7391` (`match=True`);
- prefill `499.475 s` (`272.75 tok/s`), decode 98 токенов за `296.232 s`
  (`0.33 tok/s`), `kv 136330/393216`;
- `CLEAN`, без `[hrx][ERROR]`/hang. Предупреждение prefix-cache о
  `4420 MiB > 4096 MiB` ожидаемо и не является ошибкой.

## 5. Известные ограничения / наблюдения

1. **Lossy checkpoint/restore на plane4 (Phase 3 контракт).**
   В `inkling2_host` `save_fixed/load_fixed` и `read_rows/write_rows` для
   plane4 намеренно сохраняют bf16 wire-format (см. `INKLING2_TQ4_PLAN.md`
   §checkpoint): `restore()` пересэмплирует packed SWA/global rows в bf16 и
   обратно. Поэтому строгие проверки `inkling2_spec_run`, сравнивающие
   результат после `e.restore()` с исходным `v1` (V и R0), на plane4 дают
   расхождение (`V argmax 7/8`, `max |diff|` 2.03, R0 DIFFER), тогда как
   bf16 checkpoint bit-exact и тот же тест PASS. Same-state тест без
   `restore()` подтверждает, что сам `verify8::commit/rollback` на plane4
   корректен: R0 bit-identical, R3 в noise class. Изменение checkpoint ABI вне
   рамок Phase 5A.
2. **Полный 48-app probe по host-trace** не является корректным строгим гейтом:
   накопленный дрейф verify-vs-sequential decode превышает порог `1e-1` и на
   bf16, и на plane4; штатные гейты — `spec_run`, same-state roll test и
   app0 probe.
3. **N/A switches:** на HRX `.switches`/`xrt::elf` не поддерживаются; Phase 5A
   использует standalone xclbins и host `lm_head` (G7 относится к Phase 5B).
4. **В семантике HRX:** таймаут-ветка `INKLING2_SUSPECT_FILE` для `wait_run`
   недоступна (HRX `wait()` ждёт stream без таймаута); ошибки HRX сообщает
   `hrx_report`.
5. **Мелкие ограничения HRX-пути:** `pipe=false` (нет overlap следующего run с
   текущим) и `chain=false` в verify8 (нет overlap prepare следующего шага);
   это сознательная цена сериализации одного HRX stream.

## 6. Логи и артефакты прогонов

- `/tmp/opencode/p5_before_p4.txt`, `/tmp/opencode/p5_before_bf16.txt` — baseline до Phase 5A.
- `/tmp/opencode/p5_final_p4.txt`, `/tmp/opencode/p5_final_bf16.txt`, `/tmp/opencode/p5_final_p4_384k.txt` — финальные live-замеры.
- `/tmp/opencode/p5_p5_final_*_server.log` — серверные логи.
- `/tmp/opencode/p5_spec_serial_bf16.log`, `/tmp/opencode/p5_spec_serial_p4.log` — `inkling2_spec_run`.
- `/tmp/opencode/p5_v8_roll_p4.log`, `/tmp/opencode/p5_v8_roll_p4_393k.log`, `/tmp/opencode/p5_v8_roll_bf16_131k.log` — same-state verify/rollback тест.
- `/tmp/opencode/p5_probe_p4_a0_final.log`, `/tmp/opencode/p5_probe_bf16_p0_a0.log` — probe app0.
- `/tmp/opencode/p3_needle_p4_11350.log`, `/tmp/opencode/p5_final_needle_136k_run.log` — длинный needle.
- `/tmp/opencode/p5_failclosed_p4.log`, `/tmp/opencode/p5_failclosed_verify_p4.log` — fail-closed при отсутствии plane4 xclbin.
- `/tmp/opencode/p5_final_build2.log`, `/tmp/opencode/p5_final_devkit_check.log` — финальная сборка/статические гейты.

## 7. Изменённые файлы (Phase 5A commit scope)

- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_fused.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_fused.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_verify8.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_verify8.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_prefill.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_prefill.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_fused_probe.cpp`
- `flm-dev-kit/FLM_DLL/include/buffer.hpp`
- `flm-dev-kit/FLM_DLL/include/hrx_cpp/hrx_cpp.hpp`
- `flm-dev-kit/FLM_DLL/include/npu_utils/npu_utils.hpp`
- `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/kernel/tq4_aie.h`
- `flm-dev-kit/FLM_Xclbin/Inkling2/verify_layer_plane4/kernel/tq4_aie.h`
- `src/xclbins/Inkling-2-Mini-NPU2/decode_plane4.xclbin`
- `src/xclbins/Inkling-2-Mini-NPU2/verify_plane4.xclbin`
- `src/xclbins/Inkling-2-Mini-NPU2/inkling2_decode_plane4.switches`
- `src/xclbins/Inkling-2-Mini-NPU2/inkling2_verify_plane4.switches`
- `INKLING2_TQ4_PHASE_5A_REPORT.md`
