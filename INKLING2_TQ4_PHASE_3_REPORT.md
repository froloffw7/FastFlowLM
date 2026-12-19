# Inkling2 TQ4 plane4 — Phase 3 report (`tq4-inkling2`)

Ветка: `tq4-inkling2`. Цель Phase 3: интеграция TQ4 `plane4` (`128x8`, 1088 B/key)
в движок `inkling2_npu` для host/HRX-пути (`inkling2_host` + `inkling2_prefill`) и
XRT-пути (`inkling2_fused` + `inkling2_verify8`), установка артефактов plane4,
пересборка `libinkling2_npu.so` и живые NPU-тесты.

## 1. Реализация

### 1.1 Адаптер `inkling2_tq4.hpp`

Создан `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_tq4.hpp` поверх
`flm-dev-kit/FLM_DLL/include/tq4/{tq4.hpp,tq4_plane4.hpp}`:

- `plane4_layout = flm::tq4::plane4_layout<128, 8, 16, 2>` с `static_assert`:
  `NUM_COLS=4`, `CHUNK_BYTES=2176`, `GROUP_BYTES=8704`, `KEY_BYTES=544`,
  `LAYER_KEY_BYTES=1088`, `CHUNK_CODE_BYTES=2048`, `CHUNK_RMS_BYTES=128`;
- константы device-лейаута: `P4_CARRIER_BYTES=4736` (`K 2176 + V 2176 + 384 pad`),
  `P4_REC0=10*4736=47360` (metadata одного KV-head), `P4_META_SLOT=2*REC0`;
- флаги `FLM_TQ4=1` / `FLM_TQ4_PLANE4=1` (`plane4()` требует оба; при
  `PLANE4=1` без `TQ4=1` выводится предупреждение, поведение остаётся bf16);
- `plane4_simd_name()` -> `AVX-512<128>`.

### 1.2 Host state (`inkling2_host`) и prefill (`inkling2_prefill`)

- `model::state` в режиме plane4 хранит packed-буферы `plane4_layout` на слот:
  8 global-слотов `ceil16(max_len)` строк и 40 SWA-колец по `SWA_RING=2048`;
  `conv` (`[NSLOT][3][CONV_CH]`) не изменён. Старые bf16-векторы `k/v` в p4-режиме
  не выделяются.
- Добавлены точечные `read_head_f32` / `read_row` / `write_row_f32` /
  `read_packed_row` / `write_packed_row` (AVX-512 `unpack_row4<128>` /
  `pack_row_k4_bf16<128>`), без материализации bf16-кэша.
- Host attention (`attention()` + ветка `p4s`) распаковывает строки on-demand в
  ограниченный `kf/vf` scratch (`KB=64` ключей на поток) через AVX-512; полного
  `to_bf16()`/`to_packed()` и ping-pong в per-token пути нет.
- `save_fixed`/`load_fixed` сохраняют прежний bf16 wire-format checkpoint'а;
  конвертация выполняется только на границе снапшота (SWA-1 последних строк).
- `read_rows`/`write_rows`/`slot_row`/`set_slot_row` работают через row-level
  pack/unpack; `set_max_length` при p4 сохраняет данные при grow/shrink
  (переносит K/V-плоскости в новый `plane4_layout`), SWA всегда 2048.
- `INKLING2_KV_FMT` с paged/non-bf16 форматами явно запрещён при plane4
  (ошибка `... incompatible with INKLING2_KV_FMT=...`); `set_kv_fmt` также
  fail-closed.
- `inkling2_prefill::attention_plane4()` читает старый контекст (`r < q0`) из
  packed state через `kv_access::read_head_f32`, собирает те же временные bfp16
  тайлы `pack_kv_tile` и вызывает `packed()` callback, где host пишет новые
  строки в plane4; `prefill_attn.xclbin`/`inkling2.switches` не изменялись.

### 1.3 XRT `inkling2_fused` к `inkling2_verify8`

Device-лейаут plane4 (phase2 carrier-формат):

- один слот = 4 packed-колонки (2 KV-головы на колонку);
- колонка: `[meta head0 REC0][meta head1 REC0][ceil16(keys)/16 carriers x 4736 B]`,
  две головы колонки разделяют один набор carrier'ов;
- формулы:
  - `RSS = 2*REC0 + (SWA/16)*4736 = 397 824 B` (per-column SWA-регион);
  - `RSG = 2*REC0 + (ceil16(max_len)/16)*4736` (per-column global-регион);
  - `wt_bytes = SW0 + 40*4*RSS = 103 775 232 B` (~98.97 MiB);
  - `gl_bytes = 4*4*RSG = 16*RSG` (2 BO `gl[0]/gl[1]` по 4 глобальных слота x 4 колонки).
- Теоретический предел по `BO_MAX = 2040 MiB` (`2 139 095 040 B`):
  **451 344 токена** (`gl_bytes = 2 139 080 704 B = 2039.99 MiB`);
  для 451 345 уже `2 139 156 480 B > BO_MAX`. Для **393 216 (384k)**:
  `gl_bytes = 1 863 786 496 B = 1777.45 MiB <= 2040 MiB`.
- `load_state` копирует packed-чанки host <-> device без unpack/repack
  (`m.read_packed_row` / `m.write_packed_row`), metadata/conv-ring обновляются как
  прежде; `store_state` делает range-sync только затронутых carrier-групп и
  ring-блоков, без полного `gl.sync_from_device()`/`wt.sync_from_device()`.
- `add_steps(ST_ATTN)` для plane4: split MM2S stream на metadata head (`REC0`) +
  общий column-carrier stream; S2MM scatter дескриптора нового ключа
  (`[K codes64][K rms4][V codes64][V rms4]`) в carrier-row, 376 B padding в
  scratch `P4_SINK`; добавлен 7-BD S2MM поток (ring/record/O).
- `inkling2_verify8`:
  - проверка `inkling2_caps::has_plane4()` до запуска (fail-closed, caps!=7/без
    bit2 -> ошибка с именем xclbin), проверка также в `inkling2_npu.cpp`;
  - `add_attn_p4` читает stream metadata+carrier из общего column-лейаута и
    раскладывает 4-строчные K/V-чанки (в source-файле verify rows лежат в слотах
    0..3) в целевые carrier slots по позициям `P+u` (global/SWA ring) с батчингом
    S2MM BD по стадиям (11 BD/стадия), без потери порядка y-stream
    `[ring 1056f][K chunk 576f][V chunk 576f][O 768f]`;
  - `snapshot()` сохраняет raw conv ring и plane4-срезы SWA carrier'ов
    перезаписываемых групп; `commit(keep)` восстанавливает ring rejected строк и
    только rejected row-slices в carrier'ах, сохраняя принятые строки.

### 1.4 Выбор артефактов, логи, ограничения

В `inkling2_npu.cpp`:

- при загрузке модели (после `set_max_length`) при `FLM_TQ4=1 FLM_TQ4_PLANE4=1`
  выводится:
  `[FLM]  TQ4 plane4 KV cache active (8 global + 40 SWA layers, 1088 B/tok, <MiB> MiB, AVX-512<128>)`
  (`<MiB>` — фактический размер packed host KV: 629 MiB при `-c 65536`,
  1171 MiB при clamp `130944`);
- XRT `make_fused`: `decode_plane4.xclbin` + `inkling2_decode_plane4.switches`,
  missing file -> ошибка с именем файла (не молчаливый bf16/fallback);
- XRT `make_v8`: `verify_plane4.xclbin` + `inkling2_verify_plane4.switches`,
  проверка `has_plane4` fail-closed;
- `load_drafter`: при plane4 DFlash2 явно запрещён с сообщением
  `DFlash2 is not available with FLM_TQ4_PLANE4=1 (dflash2.xclbin is not built for plane4 yet)`;
  decode идёт по одному токену;
- HRX/host path (`FLM_USE_HRX=1`) флаг plane4 не отключает: host `model::state`,
  host attention и `inkling2_prefill` работают на packed state.

## 2. Лимит контекста и clamp

- В `src/model_list.json` (`inkling-2:mini`) добавлен `max_context_length: 393216`;
  в `inkling2_host.hpp` зафиксированы `PLANE4_MAX_CONTEXT = 393216` и
  `PLANE4_PREFILL_MAX_CONTEXT = 1023 * 128 = 130944`.
- `gl_bytes` для 393216 проверен: `1 863 786 496 B <= 2 139 095 040 B`
  (`1777.45 MiB <= 2040 MiB`), т.е. 384k теоретически влезает в `gl` BO.
- **Найден жёсткий лимит prefill-дескрипторов в `seq_gen.hpp:123`:**
  `sizes {1, kv_length/128, 16, 8*KV_ROW}`; 10-битное поле размера BD не
  вмещает 1024 блока (1024 wraps to 0), максимум **1023 блока x 128 = 130 944
  токена** (то же ограничение, что `qwen3_8mtp_npu`: 130 944). Это лимит на
  `Le`/число ключей prefill-attention, ниже 384k.
- Поэтому в `inkling2_npu.cpp` (`Impl` ctor и `update_max_length`) для plane4
  действует clamp `MAX_L <= 130944` с информативным сообщением:
  `inkling2: FLM_TQ4_PLANE4=1 context clamped to 130944 tokens (prefill attention 10-bit descriptor limit = 1023 * 128; plane4 decode/verify supports up to 393216)`.
  Без plane4 поведение лимитов не менялось.
- Модель `config.json` имеет `model_max_length=1048576`; при plane4 без clamp
  prefill-attention на контексте >130944 упал бы на размере BD.

## 3. Артефакты и сборка

Скопированы в `src/xclbins/Inkling-2-Mini-NPU2/` и
`~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/` (старые файлы не тронуты):

| Артефакт | Размер, B | SHA-256 |
|---|---:|---|
| `decode_plane4.xclbin` | 538 426 | `1021bd97…b57941` |
| `inkling2_decode_plane4.switches` | 672 334 | `f1e7267b…b31cb61` |
| `verify_plane4.xclbin` | 525 389 | `19805e45…a873a6` |
| `inkling2_verify_plane4.switches` | 618 770 | `ed1e2465…7fc4e7c6` |

`verify_plane4.xclbin` проверен `inkling2_caps_test`: `caps 7 (ok)` (bit 2
PLANE4=4 установлен); базовый `verify.xclbin` — `caps 3 (ok)`.

Зарегистрированы в `flm-dev-kit/FLM_Xclbin/kernel_assignment.json` (4 новых
слота `inkling-2:mini`) и `kernel_assignment.md` (таблица и описание).

Сборка:

- `cd flm-dev-kit/FLM_DLL/detail/inkling2_npu && FLM_USE_HRX=1 make clean && FLM_USE_HRX=1 make -j8 CXX=g++-15` — OK;
- `flm-dev-kit/FLM_DLL/build/lib/libinkling2_npu.so` и
  `~/0.17-tq4/lib/libinkling2_npu.so` обновлены (1 491 648 B,
  SHA-256 `f5c52f9a…f7387668dd`);
- XRT-объекты `inkling2_fused.cpp` / `inkling2_verify8.cpp` дополнительно
  скомпилированы `g++-15` с XRT-заголовками без ошибок;
- `python3 .github/script/ci/devkit_check.py` — **`devkit_check: ok`**
  (215 units, 272 artifacts, 70 models, 445 shipped kernels);
- `git diff --check` — чисто;
- `inkling2_plane4_m2_gate.sh` (CPU M2 gate) — **`M2 GATE: PASS`** (0 skipped;
  caps `verify_plane4=7`, `verify=3`).

## 4. Проверка host state (CPU)

Отдельный synthetic host-тест (`FLM_TQ4=1 FLM_TQ4_PLANE4=1`):
`p4=1`, `bytes=124 780 544` при `max_len=4096`; round-trip `set_slot_row`/`slot_row`
(SWA slot 0 и global slot 5), `write_rows`/`read_rows` и `save_fixed`/`load_fixed`
проходят (maxdiff соответствует bf16/plane4 квантованию, без ошибок/out-of-range).

## 5. Живые NPU-тесты (`inkling-2:mini`, `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`)

Портал `~/0.17-tq4/flm` (HRX runtime), `FLM_MODEL_PATH=~/models`,
`FLM_CONFIG_PATH=src/model_list.json`, `FLM_XCLBIN_PATH=~/0.17-tq4`.
Модель: `Inkling-2-Mini-NPU2` (17.27 GB, скачана в `~/models/models/Inkling-2-Mini-NPU2`).

### 5.1 Загрузка и лог

Plane4 (`FLM_TQ4=1 FLM_TQ4_PLANE4=1`):

```
[FLM]  TQ4 plane4 KV cache active (8 global + 40 SWA layers, 1088 B/tok, 629 MiB, AVX-512<128>)
```

Baseline (`FLM_TQ4=0 FLM_TQ4_PLANE4=0`): строка plane4 отсутствует, загружается
bf16 host state.

### 5.2 Короткие тесты качества

| Тест | Baseline (`FLM_TQ4=0`, `-c 65536`) | Plane4 (`-c 65536`) | Plane4 (`-c 131072`→clamp `130944`) |
|---|---|---|---|
| `What is 17*23?` | `'391'` ✅ | `'391'` ✅ | `'391'` ✅ |
| `Spell the word banana backwards` | `'ananab'` ✅* | `'ananab'` ✅ | `'ananab'` ✅ |
| `What is the capital of France?` | `'Paris'` ✅ | `'Paris'` ✅ | `'Paris'` ✅ |

\* baseline при `max_tokens=160` обрезался на reasoning и вернул пустой content;
при `max_tokens=220` — `'ananab'`.

При `-c 393216` (Plane4) выводится clamp до `130944` и короткий тест `17*23`
возвращает `'391'`.

### 5.3 Память (`/proc/<pid>/status` после загрузки модели)

| Конфигурация | VmRSS, kB | RssAnon, kB | RssAnon, MiB | KV cache (расчёт/лог) |
|---|---:|---:|---:|---:|
| Baseline bf16, `-c 65536` | 17 052 224 | 2 695 616 | 2 632.4 | 2368.0 MiB (host bf16) |
| Plane4, `-c 65536` | 15 754 720 | 914 848 | 893.4 | 629.0 MiB |
| Plane4, `-c 131072` (clamp `130944`) | 16 311 480 | 1 470 816 | 1 436.3 | 1171.9 MiB |
| Plane4, `-c 393216` (clamp `130944`) | 16 311 396 | 1 470 812 | 1 436.3 | 1171.9 MiB |

Экономия RssAnon на `-c 65536`: **2 695 616 - 914 848 = 1 780 768 kB ≈ 1.70 GiB**
(в 2.95 раза меньше), совпадает с теоретической разницей host KV
`2368 - 629 = 1739 MiB`. На контексте `130944` (≈128k) plane4 RssAnon
1 436 MiB меньше baseline на 64k (2 632 MiB) на ~1.2 GiB и значительно ниже
baseline bf16 для 128k (~4.9 GiB). VmRSS включает file-backed страницы
mmap-модели (~14–15 GB), поэтому его разница меньше; анонимная память (KV)
показана в RssAnon.

### 5.4 Скорость (`prefill_speed_tps` / `decoding_speed_tps` из usage)

| Конфигурация/запрос | prompt tokens | prefill tok/s | decode tok/s |
|---|---:|---:|---:|
| Baseline `-c 65536`, `17*23` | 26 | 20.86 | 7.97 |
| Baseline `-c 65536`, `Paris` | 27 | 22.28 | 8.04 |
| Plane4 `-c 65536`, `17*23` | 26 | 22.18 | 7.53 |
| Plane4 `-c 65536`, `Paris` | 27 | 21.77 | 7.95 |
| Plane4 `-c 131072`, `17*23` | 26 | 25.20 | 7.93 |
| Plane4 `-c 131072`, `Paris` | 27 | 22.94 | 7.92 |

Короткие тесты показывают сопоставимую скорость (prefill в пределах шума,
decode ~5% медленнее на коротком контексте из-за unpack/AVX-512 в host attention).

### 5.5 Needle-тест на длинном контексте

Plane4, `-c 131072` (clamp `130944`), секрет `KIWI-7391` в конце документа:

| Prompt tokens (reps) | Время, s | prefill tok/s | decode tok/s | Ответ | Match |
|---:|---:|---:|---:|---|---|
| 12 032 (1000) | 50.6 | 380.69 | 5.78 | `KIWI-7391` | ✅ |
| 36 032 (3000) | 119.6 | 378.97 | 4.33 | `KIWI-7391` | ✅ |

Дополнительно проверен короткий needle на 152 токенах (ответ `KIWI-7391`) и
путь prefix-cache сохранения состояния plane4 (snapshot state 164 MiB).

### 5.6 XRT-путь и ограничения

В окружении установленный `~/0.17-tq4/flm` — HRX-сборка (`FLM_RUNTIME="hrx"`),
поэтому живые тесты выполнили host/HRX decode + NPU prefill на packed plane4
state и проверили лог/память/качество/needle. XRT-код `inkling2_fused` и
`inkling2_verify8` реализован и скомпилирован с XRT-заголовками (`g++-15`),
но live XRT-запуск `decode_plane4.xclbin`/`verify_plane4.xclbin` на этом
инстансе не выполнялся (в HRX библиотеке `inkling2_fused` намеренно пустой).
DFlash2 при plane4 отключён с явным сообщением (отдельный `dflash2.xclbin`
для plane4 не собирался).

## 6. Изменённые/добавленные файлы

- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_tq4.hpp` (новый);
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_host.hpp/.cpp`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_prefill.hpp/.cpp`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_fused.hpp/.cpp`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_verify8.hpp/.cpp`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu.cpp`;
- `flm-dev-kit/FLM_Xclbin/kernel_assignment.json` и `kernel_assignment.md`;
- `src/model_list.json` (`max_context_length: 393216` для `inkling-2:mini`);
- `src/xclbins/Inkling-2-Mini-NPU2/{decode_plane4.xclbin,inkling2_decode_plane4.switches,verify_plane4.xclbin,inkling2_verify_plane4.switches}`.
