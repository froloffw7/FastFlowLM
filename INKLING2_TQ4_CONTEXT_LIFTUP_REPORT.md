# Inkling2 TQ4 plane4 — Context liftup report (`tq4-inkling2`)

Ветка: `tq4-inkling2`. Цель: поднять потолок контекста `Inkling-2-Mini` в режиме
`FLM_TQ4=1 FLM_TQ4_PLANE4=1` со `130 944` до **384k (`393 216` токенов)** без
пересборки `prefill_attn.xclbin`, сохранив лимиты bf16-пути.

## 1. Реализация

### 1.1 Шаг 1: 2-BD reshape KV DMA в `gen_seq` (обе копии)

Синхронно изменены:

- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu_attn.hpp`
- `flm-dev-kit/FLM_Xclbin/Inkling2/prefill_attention/host/seq_gen.hpp`

Добавлены константы/проверки:

- `KV_BLK_U16 = ROUND * KV_ROW = 128 * 72 = 9216` (bf16-единицы одного 128-ключевого блока);
- `KV_BD_MAX_DIM = 1023` (10-битное поле BD, `1024` заворачивается в ноль);
- `KV_BD_SPLIT_K = 63` (`16 * 63 = 1008 <= 1023`);
- `static_assert` на `8 * KV_ROW <= 1023`, `16 * KV_BD_SPLIT_K <= 1023` и покрытие
  384k (`3072` блоков) двумя BD;
- runtime-проверка в `kv_bd`: `k >= 1`, `g >= 1`, `16 * k <= 1023`, `g <= 1023`
  (иначе `std::runtime_error`).

Логика для каждого потока K и V:

- `blocks = kv_length / 128`;
- `blocks <= 1023` (`kv_length <= 130 944`): один BD с прежними параметрами
  `{1, blocks, 16, 8 * KV_ROW}`, stride `{0, 128 * KV_ROW, 8 * KV_ROW, 1}` —
  байт-в-байт прежнее поведение;
- `blocks > 1023` (до `3072`): axis-reshape на 2 последовательных BD:
  `k = 63`, `g = blocks / 63`, `r = blocks % 63`;
  - первый BD: `size = {1, g, 16 * 63, 8 * KV_ROW}`, `stride = {0, 63 * 128 * KV_ROW, 8 * KV_ROW, 1}`, `bd+3` (K) / `bd+4` (V);
  - второй BD (если `r > 0`): `size = {1, 1, 16 * r, 8 * KV_ROW}`, сдвиг
    `off + (g * 63) * 128 * KV_ROW` bf16-единиц, `bd+5` (K) / `bd+6` (V).

BD-слоты на shim-tile `IT1`/`IT7`: `bd+0` — S2MM выход, `bd+3..6` — KV (в двух
наборах чётности `bd=0` и `bd=8`); bias-таблица использует `bd+5` на отдельном
tile `IT3`, конфликтов нет. `prefill_attn.xclbin` не пересобирался.

### 1.2 Проверка дескрипторов offline

Отдельный тест `/tmp/opencode/gen_seq_desc_test.cpp` парсит сгенерированные
`npu_sequence` слова и проверяет `size/dims/stride/offset` для
`B = 1, 8, 1023, 1024, 1025, 1070, 1071, 1500, 2047, 2048, 3071, 3072`:
`GEN_SEQ_DESC_TEST: PASS`. Для `B <= 1023` поля совпадают с прежним BD; для
`B > 1023` суммарные байты и смещения обоих BD непрерывны и равны
`B * 128 * 144 B`.

Прямые NPU-прогоны `prefill_attn.xclbin` на случайных данных против CPU-референса
(HRX host-тест, `L_wanted=1`, `Window=0`, полный `Le`-префикс):

| `L_begin` / `Le` | Блоков `B` | Тип BD | NPU, us | rel L2 | Результат |
|---:|---:|---|---:|---:|---|
| 131 072 / 131 200 (`B=1025`) | 1025 | 2-BD (63×16 + 17) | 57 916 | 0.0209 | PASSED |
| 137 088 / 137 216 (`B=1071`) | 1071 | 1 BD reshape (`r=0`, 63×17) | 65 181 | 0.0216 | PASSED |
| 393 088 / 393 216 (`B=3072`) | 3072 | 2-BD (63×48 + 48) | 116 322 | 0.0246 | PASSED |
| 131 072 / 135 168 (`rounds=32`, `B=1025..1056`) | 1025..1056 | 32 раунда подряд 2-BD | 1 042 560 | 0.0210 | PASSED |

Ошибки `rel L2 ~0.02` — штатный уровень bfp16/bf16 attention-пути.

### 1.3 Шаг 2: снятие clamp 130 944 -> 393 216, сохранение bf16-лимитов

- `inkling2_host.hpp`: `PLANE4_MAX_CONTEXT = 393216`; удалён временный
  `PLANE4_PREFILL_MAX_CONTEXT = 1023 * 128`; добавлены
  `BF16_PREFILL_MAX_CONTEXT = 1023 * 128 = 130 944` и
  `BF16_XRT_MAX_CONTEXT = 112832`.
- `inkling2_npu.cpp`: `plane4_context_limit` теперь ограничивает только
  `PLANE4_MAX_CONTEXT = 393216`; добавлен `bf16_context_limit` — для bf16
  `min(model_max, 130944)` (HRX) и `min(..., 112832)` (XRT), с предупреждением
  при clamp. Используется в `Impl` ctor и `update_max_length`.
- `inkling2_fused.cpp`: `static_assert`, что `112832` точно соответствует
  лимиту bf16 `gl_bytes <= BO_MAX` (2040 MiB) при текущей формуле `RSG`.
- `inkling2_prefill.cpp`: проверено выделение `att_kv`
  (`2 * Le * NKV * KV_ROW` bf16-элементов): при `Le = 393 216` это
  `452 984 832` элементов = **905 969 664 B ≈ 864.0 MiB** на lane, меньше
  `BO_MAX = 2040 MiB`; вычисления `half`, `kv_elems`, `2*half*sizeof(u16)` и
  смещения упаковки ведутся в `size_t` (переполнения `int32` нет). Явно
  подсвечены `kv_elems` и `kv_elems * sizeof(u16)`.

### 1.4 Дополнительно: устранена HRX-гонка BO-аллокаций при split-prefill

При первом живом прогоне needle `~136k` prefill прошёл 32 из 34 чанков и в
чанке 33 упал с:

```
[hrx][ERROR] run::wait hrx_stream_wait: ... INVALID_ARGUMENT; semaphore already signaled past 28354
```

Причина — не BD (прямые NPU-тесты выше зелёные): на HRX `hrx_buffer_allocate/
release` выполняются на общем `rt().stream`, а split-половины prefill вызывали
`reserve()` (рост `att_kv` с каждым чанком) вне `npu_mu`, одновременно с
NPU-run/ожиданием другого потока. Это известная особенность HRX (см.
`detail/minicpm_ocr_npu/README.md`, §7). В `inkling2_prefill::reserve()` добавлена
сериализация роста буфера с NPU-запусками через `npu_mu` (порядок блокировок
`npu_mu -> alloc_mu`, повторная проверка размера); после этого прогон `136 232`
токенов прошёл без ошибок.

## 2. Сборка, артефакты и статические гейты

- `cd flm-dev-kit/FLM_DLL/detail/inkling2_npu && FLM_USE_HRX=1 make clean && FLM_USE_HRX=1 make -j8 CXX=g++-15` — OK.
- XRT-объекты `inkling2_fused.cpp`, `inkling2_prefill.cpp`, `inkling2_npu.cpp`
  дополнительно скомпилированы `g++-15` с XRT-заголовками — OK.
- `python3 .github/script/ci/devkit_check.py` — **`devkit_check: ok`**
  (215 units, 272 artifacts, 70 models, 445 shipped kernels).
- `git diff --check` — чисто.
- `libinkling2_npu.so`: 1 500 368 B,
  SHA-256 `56f841c4dcc8ebf99e6209e440dfa48ac4b07af5f01fc0f40f6bded0831ed7ec`;
  обновлены `flm-dev-kit/FLM_DLL/build/lib/libinkling2_npu.so` и
  `~/0.17-tq4/lib/libinkling2_npu.so`. `/opt/fastflowlm/0.17-tq4/lib/` в
  окружении read-only (`Read-only file system`), копирование туда не выполнено.

## 3. Живые NPU-тесты (`inkling-2:mini`, HRX, `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`)

### 3.1 Полный контекст 384k (`-c 393216`)

Лог загрузки (без clamp):

```
[FLM]  TQ4 plane4 KV cache active (8 global + 40 SWA layers, 1088 B/tok, 3349 MiB, AVX-512<128>)
[FLM]  Model loaded in 6.92 s
```

`3349 MiB` — точный размер packed plane4 KV:
`8 * 393216 * 1088 + 40 * 2048 * 1088 = 3 511 681 024 B = 3349.0 MiB`.
В формулировке задания указано `3353 MiB`: разница ~3.7 MiB — это состояние
`conv` (48 слотов × 3 × 6656 × 4 B = 3 833 856 B ≈ 3.66 MiB), не входящее в
`plane4_kv_bytes()`; строка лога печатает именно KV.

Память после загрузки (`/proc/<pid>/status`):

| Метрика | kB | MiB/GiB |
|---|---:|---:|
| `VmRSS` | 18 539 612 | 17 681.8 MiB (~17.27 GiB) |
| `RssAnon` | 3 700 132 | 3 528.6 MiB (~3.45 GiB) |
| `RssFile` | 14 839 480 | 14 152.0 MiB |
| `VmSize` | 37 531 032 | 35 792.2 MiB |

Для сравнения: при старом clamp `130 944` `RssAnon` был `1 470 812 kB`
(1 436.3 MiB); прирост `+2 229 320 kB = +2 177.1 MiB` соответствует разнице
plane4 KV `3349.0 - 1171.9 = 2177.1 MiB`.

Короткий запрос `What is 17*23?` → **`'391'`** (match=True), usage
`prompt_tokens=26, completion_tokens=47, kv=73/393216`, prefill 1.32 s
(19.74 tok/s), decode 8.12 s (5.79 tok/s).

### 3.2 Пробой барьера 130 944 (`-c 145000`, needle ~136k)

Параметры: `reps=11350`, `max_tokens=200`, секрет `KIWI-7391` в конце промпта.

- Загрузка без clamp:
  `TQ4 plane4 KV cache active (8 global + 40 SWA layers, 1088 B/tok, 1288 MiB, AVX-512<128>)`.
- `prompt_tokens = 136 232` (> `130 944`), 34 чанка prefill;
  чанк 32 последним раундом и чанки 33–34 (раунды с `B > 1023`, `B` до `1065`)
  идут через 2-BD reshape.
- Итог запроса:
  - ответ: **`KIWI-7391`**, match=True;
  - prefill: `136 232` токенов за `521.466 s` → **`261.25 tok/s`**;
  - decode: `86` токенов за `39.029 s` → **`2.20 tok/s`**;
  - `kv 136318/145000`, `finish stop`, HTTP 200;
  - ошибок BD / HRX в логе нет; prefix-cache предупредил, что снимок 136k
    (4420 MiB) не сохранён из-за лимита `--prefix-cache-mb 4096`.
- Примечание к скорости: на коротком контексте 36 032 токена тот же бинарник
  даёт `362.89 tok/s` prefill / `3.99 tok/s` decode (контрольный прогон
  `reps=3000` → `KIWI-7391`); на 136k средняя скорость ниже ожидаемых в задании
  `~370+ tok/s` из-за роста доли global attention (`O(L)` на чанк / `O(L²)`
  суммарно) и host-упаковки KV-префикса на каждый чанк. NPU prefill при этом
  проходит без ошибок и даёт корректный ответ.

### 3.3 Контроль bf16-лимита (`FLM_TQ4=0`, `-c 145000`)

Лог загрузки:

```
[FLM]  inkling2: bf16 context clamped to 130944 tokens (upstream bf16 limits: prefill 10-bit descriptor = 130944, XRT gl BO_MAX = 112832)
[FLM]  Model loaded in 6.34 s
```

`VmRSS = 19 628 472 kB`, `RssAnon = 4 788 672 kB` (4676.4 MiB). Для XRT-сборки
bf16-потолок дополнительно ограничен `112 832` (`BF16_XRT_MAX_CONTEXT`,
подтверждён `static_assert` в `inkling2_fused.cpp`).

## 4. Изменённые файлы

- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu_attn.hpp`
- `flm-dev-kit/FLM_Xclbin/Inkling2/prefill_attention/host/seq_gen.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_host.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_fused.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_prefill.cpp`
- `INKLING2_TQ4_CONTEXT_LIFTUP_REPORT.md` (этот отчёт)
