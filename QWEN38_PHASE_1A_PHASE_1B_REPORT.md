<!--
  Copyright © Advanced Micro Devices, Inc., or its affiliates. All rights reserved.
  Portions of this file consist of AI-generated content.
-->

# Qwen3.8 MTP NPU: отчёт по Phase 1A + Phase 1B (ветка `tq4-kv`)

Дата: 2026-12-18. Ветка: `tq4-kv`. Изменения без правки `.xclbin`,
RTP-адресов и формата `plane4`.

## 1. Что изменено

### Phase 1A — единый предикат гибридности и устранение пинг-понга `to_packed` ↔ `to_bf16`

- `flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu/verify/verify_cpu.hpp`
  - В `namespace qwen38` вынесена inline-функция `uses_hybrid_attn(int attn_ctx)`:
    учитывает `FLM_Q38_FORCE_HYBRID_ATTN` и условие
    `attn_ctx >= 0 && attn_ctx + npu_lm_head_8::ROWS > attn_cache::decode_window()`.
  - `verify_cpu::run()` использует `uses_hybrid_attn(stack_->attention_cache_len())`
    вместо локальной копии предиката.
- `flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu/qwen3_8mtp_npu.cpp`
  - В `prefill_verify()` и `_verify_window()` вычисляется
    `hybrid = qwen38::uses_hybrid_attn(stack.attention_cache_len())`.
  - При `qwen38::tq4::enabled()`:
    - `hybrid` → `stack.to_bf16_attn_caches()`; если
      `!qwen38::tq4::plane4() && !qwen38::tq4::prefill_bf16()`, бросается
      `std::runtime_error("hybrid attention above the decode window requires FLM_TQ4_PREFILL_BF16=1")`;
    - `!hybrid` → прежняя логика:
      `verify_tq4() ? stack.to_packed_attn_caches() : stack.to_bf16_attn_caches()`.
  - В `prefill_verify()` при `hybrid` добавлен guard headroom
    `attn_ctx + PREFILL_CHUNK > MAX_L` с понятной ошибкой — аналог guard в
    `_verify_window()`, не даёт выйти за BO на верхней границе `130 816`.

### Phase 1B — точечный DMA-flush новых строк в `append_rows()`

- `flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu/verify/npu/attn_layer.hpp`
  - В `append_rows()` сохраняется `const int base_row = seen_;` до обновления
    курсора; все записи новых строк идут по `base_row + r`, в конце
    `seen_ = base_row + n`.
  - Вместо полного `cache_.sync_to_device()` для `n` добавленных строк K и V
    делаются два вызова `sync_range_to_device_exact`:
    ```cpp
    if (n > 0) {
        const size_t row_bytes = (size_t)DKV * sizeof(bf16);
        cache_.sync_range_to_device_exact((size_t)t.k_at(base_row) * sizeof(bf16),
                                          (size_t)n * row_bytes);
        cache_.sync_range_to_device_exact((size_t)t.v_at(base_row) * sizeof(bf16),
                                          (size_t)n * row_bytes);
    }
    ```
  - Проверено, что `to_bf16()` при `packed_ == true` по-прежнему выполняет
    полный `cache_.sync_to_device()` в обеих ветках (plane4 после
    `unpack_plane*`, non-plane4 после распаковки строк), поэтому старый
    контекст гарантированно заливается на устройство при единоразовом переходе.

## 2. Сборка и статические гейты

- Команда:
  `cd flm-dev-kit/FLM_DLL/detail/qwen3_8mtp_npu && FLM_USE_HRX=1 make clean && FLM_USE_HRX=1 make -j8 CXX=g++-15`
  - Успешно; `libqwen3_8mtp_npu.so`: 1 888 016 B,
    md5 `9219dccfbfa2af7db1dc130a04ef6f41`.
  - Лог: `/tmp/opencode/s21_phase1_final_build.log`.
  - Новых предупреждений в изменённых файлах нет (остались только
    существующие предупреждения в общих заголовках `include/`).
- `tq4_plane4_test` (сборка с AVX-512, `g++-15 -O2 -std=c++20 -fopenmp`):
  `M2 GATE: PASS (all checks)`.
  - Бинарь: `/tmp/opencode/s21_phase1_tq4_plane4_test`.
  - Лог: `/tmp/opencode/s21_phase1_tq4_plane4_test.log`.
- `python3 .github/script/ci/devkit_check.py` → `devkit_check: ok`
  (`/tmp/opencode/s21_phase1_final_devkit_check.log`).
- `python3 -m unittest discover -s ci -p 'test_*.py' -t ci` → `Ran 628 tests … OK`
  (`/tmp/opencode/s21_phase1_test_devkit.log`).
- `git diff --check` — чисто.
- Обновлены библиотеки:
  - `~/0.17-tq4/lib/libqwen3_8mtp_npu.so` — md5 `9219dccfbfa2af7db1dc130a04ef6f41`;
  - зеркало `~/flm-tq4/lib/libqwen3_8mtp_npu.so` — тот же md5.

## 3. Живой NPU (`qwen3.8-mtp:27b`, plane4)

Условия всех прогонов: пакет `/tmp/opencode/flm_s21_phase1` (lib md5
`9219dccf…`), переменные
`FLM_TQ4=1 FLM_TQ4_VERIFY=1 FLM_TQ4_PREFILL_BF16=1 FLM_TQ4_PLANE4=1`,
один инстанс `/dev/accel/accel0`. В каждом логе загрузки присутствует:
`attention verify: attention_layer_plane4.xclbin, RTP qk 43008, kv 20768`.
После каждого сервера проверено отсутствие процессов `flm-real`/`flm serve`.

### 3.1 Регрессия ≤32k

Лог: `/tmp/opencode/s21_short_gate.log` (`-c 12288`).

| Запрос | Ответ / md5 | Метрики |
|---|---|---|
| `17*23` | `391`, md5 `5a4b25aaed25c2ee1b74de72dc03c14e` | prompt 27, completion 4 |
| `BANANA` | `2 + 2 is 4.` + `BANANA`, md5 `ed1944cda868c1cca98395f85c42c85e` | prompt 30, completion 12 |
| `Paris` | `Paris`, md5 `e20d37a5d7fcc4c35be6fc18a8e71bfa` | prompt 22, completion 2 |
| exact-512 | md5 `0e6395ad974bd16c37d99d242a35ca8d` (== эталон) | prompt 8426, completion 512, prefill `78.58 s / 107.23 tps`, decode `131.95 s / 3.880 tps` |

### 3.2 Принудительный гибрид на 17k

- Точный needle-промпт 17 000 токенов, `-c 20480`, `--prefix-slots 0`,
  `FLM_Q38_FORCE_HYBRID_ATTN=1` vs normal:
  `KIWI-7391`, md5 `724f7802ddd2866e3c9a75292d278467` — **идентично** обоим
  режимам (`completion 8`).
  - Лог: `/tmp/opencode/s21_phase_forced17_short.log`.
- Дополнительно длинная генерация (45 токенов normal / 49 forced) на
  17k needle-промпте: оба режима выдали `KIWI-7391` первым токеном и связный
  текст; во время decode `VmRSS` стабилен (Δ ~11–34 КБ), повторных
  pack/unpack не наблюдается.
  - Лог: `/tmp/opencode/s21_phase_forced17.log`.
  - Примечание: свободный текст двух реализаций (4-битный verify-кернел vs
    bf16 prefill-ядро) может отличаться формулировками; точный
    детерминированный answer совпадает байт-в-байт.

### 3.3 Переход 32 760 → 32 761 и `L = 33 000`

Сервер `-c 36864`, `--prefix-slots 0`, оба запроса подряд на одном процессе.
Лог: `/tmp/opencode/s21_phase_transition33.log`.

| Prompt tokens | Completion | Ответ | Prefill | Decode | Verify | kv |
|---|---|---|---|---|---|---|
| 32 760 | 50 | `KIWI-7391` + связный текст, md5 `8a57135f8b5234ac35dd661dd13aa3b0` | `369.60 s / 88.64 tps` | `89.03 s / 0.562 tps` | `228.6 ms/row` | `32809/36864` |
| 33 000 | 50 | тот же точный ответ, md5 `8a57135f8b5234ac35dd661dd13aa3b0` | `372.29 s / 88.64 tps` | `88.92 s / 0.562 tps` | `234.0 ms/row` | `33049/36864` |

- 32 760: первый verify-цикл ещё non-hybrid (один раз pack), при переходе
  контекста через 32 761 происходит один `to_bf16`, далее гибридный путь
  работает с bf16 без обратного pack/unpack.
- Память (сэмплирование `/proc/<pid>/status` каждые 0.5 с,
  `/tmp/opencode/s21_p1_33k_lp32760.mem.json`,
  `/tmp/opencode/s21_p1_33k_lp33000.mem.json`):
  - decode `VmRSS` Δ `25.8 КБ` (32760) и `2.3 КБ` (33000);
  - `VmSize` после короткого прогрева (~20 с; HRX сохраняет native mappings
    в `VmSize` по дизайну) выходит на плато `49.03 ГБ` / `50.79 ГБ` и далее
    не растёт; BO churn и утечек нет.

### 3.4 Длинный контекст `L = 65 000` (`-c 65536`)

Лог: `/tmp/opencode/s21_phase_long65.log` (`--prefix-slots 0`, один сервер).

- prompt `65000`, completion `47`, finish `stop`.
- Ответ: `KIWI-7391` + два связных предложения про quick brown fox / lazy dog,
  md5 `4cac012e2776431a46180c5a33ff1e09`.
- prefill `818.64 s / 79.40 tps`, decode `98.65 s / 0.476 tps`,
  verify `290.7 ms/row`; kv `65046/65536`.
- Память: decode `VmRSS` Δ `21.1 МБ`; `VmSize` после прогрева ~22 с выходит
  на плато ~`51.6 ГБ` и держится до конца генерации; OOM/NaN/ошибок нет.
  Серия: `/tmp/opencode/s21_p1_65k_lp65000.mem.json`.

### 3.5 Длинный контекст `L = 98 000` при `-c 100000`

Лог: `/tmp/opencode/s21_phase_long100.log` (`--prefix-slots 0`, один сервер).

- prompt `98000`, completion `47`, finish `stop`.
- Ответ: тот же точный связный ответ с `KIWI-7391`, md5
  `4cac012e2776431a46180c5a33ff1e09`.
- prefill `1406.97 s / 69.65 tps` (~23.5 мин), decode `118.32 s / 0.397 tps`,
  verify `329.0 ms/row`; kv `98046/100000`.
- Память: decode `VmRSS` старт `17.22 ГБ` → финиш `16.96 ГБ`, колебания в
  пределах ±0.3 ГБ; `VmSize` после прогрева (~27 с) на плато ~`53.4 ГБ`
  (единственный начальный прирост HRX-mappings на ~15 с, далее без роста);
  OOM/NaN/исключений нет.
  Серия: `/tmp/opencode/s21_p1_100k_lp98000.mem.json`.

## 4. Итог

- Phase 1A и Phase 1B реализованы и проверены статически и на живом NPU.
- Регрессия ≤32k (включая exact-512) и принудительный гибрид 17k зелёные.
- Переход `32760 → 32761` и длинные контексты `33k / 65k / 98k` отвечают
  точно и связно, без OOM/NaN; память стабильна (BO churn отсутствует).
- `.xclbin`, RTP-адреса и формат `plane4` не изменялись.
- `TQ4_HANDOFF.md` обновлён (Session 21), изменения закоммичены в `tq4-kv`.
