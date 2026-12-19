# Inkling2 TQ4 pre-phase report (`tq4-inkling2`)

Ветка: `tq4-inkling2` от `tq4-kv` (`4ae45409`).

## 1. Phase 1 — общий слой (`128x8`, `ROTARY_DIM == 0`)

### 1.1 `flm-dev-kit/FLM_Xclbin/common/kernel/tq4_aie_common.h`

- Разрешён `ROTARY_DIM == 0` в `geometry` (`ROTARY_DIM >= 0 && <= DH && % 2 == 0`) и в `rope_geometry`.
- У `rope_geometry` добавлен `HAS_ROPE = ROTARY_DIM > 0`; при `ROTARY_DIM == 0`
  `ROTARY_HALF = ROTARY_VECS = 0`, `BYPASS = DH`, `BYPASS_VECS = DH / VEC`.
- Полный `DH`-WHT кодбука (`wht`, `to_domain`/`from_domain`, `rotate_row_f32`,
  `rotate_row_bf16`, `pack_row_*`) не изменялся и не обусловлен `ROTARY_DIM`: RoPE
  в общем заголовке — только метаданные геометрии, а вращение в kernel-адаптере
  должно быть обёрнуто в `if constexpr (G::ROTARY_DIM > 0)`.

### 1.2 `flm-dev-kit/FLM_Xclbin/common/iron/tq4.py`

- В `TQGeometry` добавлено поле `rotary_dim: Optional[int] = None` с проверкой
  диапазона `[0, head_dim]` и чётности.
- `rope_code_off == 0` при `rotary_dim == 0` (при `None`/ненулевом значении
  сохранена прежняя формула `src_heads * head_dim * 2`).
- В `summary()` добавлен ключ `rotary_dim` (для `None` печатается `head_dim`).
- В `self_check()` добавлена геометрия `"128x8"`:
  `TQGeometry(head_dim=128, kv_heads=8, rotary_dim=0)`:

| Параметр | Значение |
|---|---:|
| `num_cols` | 4 |
| `chunk_code_bytes` / `chunk_rms_bytes` | 2048 / 128 |
| `chunk_bytes` / `group_bytes` | 2176 / 8704 |
| `key_bytes` / `layer_key_bytes` (K+V) | 544 / 1088 |
| `cu_code_bytes` / `cu_rms_bytes` / `cu_bytes` | 1024 / 64 / 1088 |
| `scratch_elems` / `scratch_bytes` | 2048 / 4096 |
| `rope_col_bytes` / `rope_tail_bytes` | 1088 / 4352 |
| `rope_code_off` / `rope_pass_bytes` | **0** / 4352 |

Проверка: `tq4.self_check()` проходит для `128x2`, `128x4`, `128x8`, `256x2`,
`256x4`.

## 2. Step 2.1 — численный симулятор `Inkling2` attention на `128x8`

Файл: `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_sim_test.cpp`.

Сборка:

```bash
g++ -O2 -std=c++20 -Wall -Wextra -Iflm-dev-kit/FLM_DLL/include \
  flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_sim_test.cpp \
  -o /tmp/opencode/inkling2_plane4_sim_test
```

Что моделируется (DH=128, NH=24, NKV=8, GQA 3:1, REL_EXT=1024, SWA=1024):

1. Сырой поток K/V -> `conv_head` (4 тапа, динамические тапы на global-слоях,
   `inv = 1/3` для global и `1/sqrt(5)` для SWA) -> K `l2_clip(22.6274)` /
   V `rms_norm` -> bf16.
2. `pack_row4` (4-bit Lloyd-Max + 16-bit rms, полный 128-WHT) в реальную
   раскладку `plane4_layout<128, 8>` (4 колонки, chunk 2176 B, group 8704 B,
   64 B кодов + 4 B rms на ключ/голову; сигнальные `0xA5` в незанятых строках).
3. Регистровый декодер: `decode8()` берёт 4 байта кодов (8 nibble-ов) и
   возвращает `vector<bf16,8>` центроидов без bf16 scratch-тайла.
4. `Q forward WHT` (`to_domain` с seed `0x1234`) -> `Q·K_centroids * rms_K /
   sqrt(128)` -> `+ rel_bias[1024][16]·R` -> `+ sink` (sink — дополнительный
   zero-value logit softmax) -> softmax -> `P * rms_V · V_centroids` ->
   `O inverse WHT` (`from_domain`) -> `* sigmoid(gate)` -> bf16-выход.
5. Эталон: та же bf16-подготовка Q/K/V/R/gate/rel_bias, dot/softmax в double,
   без 4-bit квантования и WHT.

Результаты (детерминированный прогон; ASan+UBSan чистый):

| Кейс | N | T | ring | window | Cosine | SNR, dB | Rel-L2 | MaxAbs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `global_conv_512` (dynamic `conv_head`) | 512 | 4 | 0 | 0 | 0.993447 | 18.83 | 0.11438 | 0.01452 |
| `swa_ring1024` (перезапись кольца) | 2304 | 4 | 1024 | 1024 | 0.993025 | 18.57 | 0.11791 | 0.01637 |
| `swa_ring2048` (`SWA_RING=SWA+SUB`) | 2304 | 4 | 2048 | 1024 | 0.995016 | 20.02 | 0.09975 | 0.01203 |
| `partial_group_1003` (последняя группа 11/16) | 1003 | 4 | 0 | 0 | 0.993932 | 19.17 | 0.11000 | 0.01200 |
| `partial_group_17` (1/16 в последней группе) | 17 | 1 | 0 | 0 | 0.994412 | 19.53 | 0.10557 | 0.07140 |
| `swa_short_decode` (decode-подобный T=1) | 64 | 1 | 0 | 1024 | 0.993936 | 19.17 | 0.10996 | 0.04385 |

Все кейсы `PASSED` (порог sanity: Cosine > 0.98, RelL2 < 0.20). Для partial
group дополнительно проверено, что незанятые строки последней 16-key группы в
K/V codes+rms остались нетронутыми (`0xA5`).

## 3. Step 2.2 — пробная компиляция прототипа `verify_layer` под Peano

Базовый `verify_layer` и прототип собирались **в изолированных копиях**,
исходники и `verify.xclbin` в репозитории не менялись:

- базовая копия: `/tmp/opencode/base_verify_layer`
- прототип: `/tmp/opencode/verify_layer_plane4`
- patch прототипа: `/tmp/opencode/verify_layer_plane4.patch`

Инструменты: `MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie`,
`PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie`,
`clang version 22.0.0 ... a36c62b9`.

### 3.1 Что изменено в прототипе

- Новый адаптер `kernel/tq4_aie.h`:
  - `geometry<128, 16, 8, 8, 4, 0>` и `rope_geometry<128, 0, 16>`;
  - `static_assert` на `ROTARY_DIM == 0`, `ROTARY_VECS == 0`,
    `BYPASS_VECS == 8`, `INV_SQRT == 1/sqrt(128)`, кодовую таблицу;
  - `decode8()` — регистровый декодер 4 кодовых байт -> `aie::vector<bf16,8>`.
- `kernel/attn_scores.hpp`: `qk_dot_p4()` — QK по plane4-блоку
  `[8 records][64 B codes] + [8][4 B rms]`, без раскрытия bf16 K-тайла;
  `score_unit()` под `-DPLANE4_KV` вызывает его для партнёрского скоринга.
- `kernel/glue.hpp`:
  - `attn_tail_p4()` — PV по plane4 V-блоку с регистровым декодером;
  - `attn_unit_p4()` и вызовы в cache/rows-of-pass путях под `-DPLANE4_KV`;
  - **алиасинг dead-буферов**: `X_KE`/`X_VE`/`X_INK` вынесены в неиспользуемую
    область `[X_QB, X_GF)` арены `a` (`q`/`r` живут в `b`, партнёрском `sc`):
    `X_KE=8272`, `X_VE=8528`, `X_INK=8800` (128-B aligned),
    `X_GF=9312`, `X_ST=10080`, `X_RING=11872`, `X_SH=12896`, `X_END=13140`.
    Это уменьшает `GLUE_A` в `iron/verify_aie.py` с `15060` до `13140` floats
    (`60240 -> 52560 B`, **-7680 B**).
  - Прототип компиляционный: под `PLANE4_KV` QK использует hi-компоненту Q
    (одна половина bf16-split), rows-of-pass направлены в p4-декодер, а выход
    кольца идёт `write(a+X_RING, 1024)` (без старого 1536-float хвоста).

### 3.2 Компиляция и маршруты

```bash
cd /tmp/opencode/verify_layer_plane4
export MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie
export PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie
source flm-dev-kit/FLM_Xclbin/setup.sh
make kernel -j8 KERNEL_ARGS=-DPLANE4_KV
make bitstream -j8 KERNEL_ARGS=-DPLANE4_KV
python3 check_routes.py \
  build/bitstream/from_iron/verify.mlir.prj/input_physical.mlir \
  build/mlir/verify.mlir
```

- `make kernel` — успешно для всех 5 объектов (`glue_up.o`, `glue_dn.o`,
  `decode_core.o`, `decode_core_hn.o`, `hub.o`).
- `make bitstream` — IRON -> ELF всех 32 core-ов и CDO прошли;
  `check_routes.py`: **`OK (9 packet flows, 32 circuit flows)`**.
- Финальная упаковка `.xclbin` остановилась только на отсутствующем в окружении
  `xclbinutil` — та же ошибка у базовой копии; базовый `verify.xclbin` не
  пересобирался и не изменялся.
- **Program memory — узкое место**: у базового `glue_up` `.text = 15808 B`,
  у прототипа **`.text = 16336 B`** (лимит 16 KiB = 16384 B, остаток **48 B**).
  Первая версия с hi+lo Q и отдельной noinline `decode8` дала `.text = 20064 B`
  и упала на CDO: `_XAie_LoadProgMemSection():231: Overflow of program memory`.
  Сжатие (inline `decode8`, одна Q-компонента, удаление старого bf16-attn пути
  из `glue_up`) позволило уложиться. Остальные ядра прототипа:
  `decode_core` 14768 B, `decode_core_hn` 13200 B, `glue_dn` 14352 B,
  `hub` 15632 B (без изменений).

### 3.3 AIE2 local memory — точный отчёт по ядрам и core-ам

Бюджет одного compute tile: **64 KiB = 65536 B**. Полная занятость =
`stack` (резерв из IRON) + IRON-буферы на этом tile + ELF `.data/.rodata/.bss`
(в линкерном скрипте `.data` и `.rodata` слиты в секцию `.data`, `.bss`
отдельно). Остаток = `65536 - used`.

#### Прототип `verify_layer_plane4` (`-DPLANE4_KV`)

| Ядро / cores | Кол-во tile | stack | IRON buffers | ELF `.data` (вкл. `.rodata`) | ELF `.bss` | Всего занято | Свободно | Базовый free |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `glue_up.o` (row 2, col 0..7) | 8 | 5120 | 52560 (`ga_2_j`) | 56 | 0 | **57736** | **7800** | 152 |
| `decode_core.o` (row 3 col 0..7 + row 4 col 1..7) | 15 | 5120 | 59840 | 64 | 0 | **65024** | **512** | 544 |
| `decode_core_hn.o` (row 4 col 0) | 1 | 5120 | 59840 | 36 | 0 | **64996** | **540** | 540 |
| `glue_dn.o` (row 5 col 1..7) | 7 | 5120 | 49536 | 24 | 0 | **54680** | **10856** | 10856 |
| `hub.o` (row 5 col 0) | 1 | 4096 | 7872 (fixed 0x8000..0xA200) | 76 | 16 | **41564** | **23972** | 23972 |

Детали по памяти:

- `glue_up`: `5120 + 52560 + 56 = 57736 B`, свободно **7800 B** (было 152 B;
  выигрыш **+7648 B** с учётом +32 B `.rodata` на `CB4_BITS`). Разбиение
  `.rodata` = 24 B (`exp2_v`) + 32 B (`CB4_BITS`), `.data`/`.bss` = 0.
  Адрес `ga_2_j`: `5120..57680 B`; data region линкера `0x1EB0 = 7856 B`,
  `7856 - 56 = 7800`.
- `decode_core`: `5120 + 59840 + 64 = 65024 B`, свободно **512 B**
  (`.rodata` 64 B: 32 B локальная + 32 B `CB4_BITS`; потеря 32 B против
  базовых 544 B).
- `decode_core_hn`: `5120 + 59840 + 36 = 64996 B`, свободно **540 B**.
- `glue_dn`: `5120 + 49536 + 24 = 54680 B`, свободно **10856 B**.
- `hub`: stack 4096; буферы `hub_out/hub_in/hub_args/hub_tr/hub_tk` (7872 B)
  стоят по фиксированным адресам `0x8000..0xA200` (макс. смещение 41472 B),
  ELF `.data` 76 + `.bss` 16 = 92 B; занято/покрыто адресным диапазоном
  `41472 + 92 = 41564 B`, свободно **23972 B** (`data region 24064 - 92`);
  между концом stack (4096) и 0x8000 остаётся незанятый промежуток 28672 B.
- Memtile row 1: буферы не выделяются (0 B), 65536 B свободны.
- Только программная часть (`stack + ELF .data/.rodata/.bss`, без IRON-буферов):
  максимум `5184 B` (`decode_core`), т.е. с большим запасом < 64 KiB; именно
  IRON-арены `ga_2_j`/`sc_3_j` определяют реальный остаток local memory.

#### Базовый `verify_layer` (для сравнения)

| Ядро | tile | stack | buffers | ELF `.data` | `.bss` | Всего | Свободно |
|---|---:|---:|---:|---:|---:|---:|---:|
| `glue_up.o` | 8 | 5120 | 60240 | 24 | 0 | 65384 | **152** |
| `decode_core.o` | 15 | 5120 | 59840 | 32 | 0 | 64992 | **544** |
| `decode_core_hn.o` | 1 | 5120 | 59840 | 36 | 0 | 64996 | **540** |
| `glue_dn.o` | 7 | 5120 | 49536 | 24 | 0 | 54680 | **10856** |
| `hub.o` | 1 | 4096 | 7872 | 76 | 16 | 41564 | **23972** |

Итог: после алиасинга `X_KE`/`X_VE`/`X_INK` основное давление снято с
`glue_up` (152 -> 7800 B); самым тесным по local memory остаётся
`decode_core` (512 B свободно), а по program memory — `glue_up` (48 B до 16 KiB).

## 4. Step 3 — отдельный план адаптации `dflash2.xclbin` (read-only разбор)

### 4.1 Что реально читает `dflash2.xclbin`

`dflash2_layer/Makefile:4-5` собирает `verify.xclbin`, который в модели лежит
как `dflash2.xclbin`. В нём два независимых attention-пути:

1. **Активный путь драфтера** (stream cores `kernel/decode_core.cc`):
   `OP_ATTN = 13` над **собственным 2048-строчным ring драфтера**.
   `dflash2_matmul.cpp` шлёт только `OP_GEMMB (11)`, `OP_PROJ8 (8)` и
   `OP_ATTN (13)`; `OP_GLUE (>=16)` не отправляется никогда. Поэтому в
   production `dflash2.xclbin` читает:
   - веса/буферы `wt`/`a_wt` и `io`/`a_io`;
   - **собственный draft ring** в `a_wt`: 5 слоёв × 16 каналов × 98 units ×
     4736 B = **37,130,240 B** (`A_RING = 2048`, `UNIT = 4736`, `A_CU = 98`,
     `A_HDRU = 2`, `bfp16ebs8` для K и V^T, 2 копии K под max-pass);
   - target KV cache (`gl` / таргетный `wt`) **не читается** в живом пути
     драфтера.
2. **Мёртвый в драфтере путь target attention** (glue cores
   `kernel/glue.hpp`, `OP_ATTN = 17`, байт-в-байт как в
   `decode_layer/kernel/glue.hpp`): он умеет читать target-кэш (bf16 records,
   512 B на голову/позицию; `UNIT=4736 B` на 8 records с payload 4096 B, т.е.
   86.5 %), SWA ring 1024 / rel_bias / conv ring в region `wt + g*RS`, но
   драфтер его не запускает. Цифры target-кэша для справки: SWA 1024 ключа =
   138 units/голова = 653,568 B/голова = **5,228,544 B/слой/токен**;
   глобальный кэш на 32k = **155,568,128 B/слой/токен** (8 global-слоёв
   ≈ 1.24 GB на токен; в BO `gl` 1,244,545,024 B при MAX_L=32768).

Draft ring подробнее:
- payload одного слоя: 8 голов × 256 значений (K+V) × 9/8 B = 2304 B/позицию;
  2048 позиций = 4,718,592 B/слой; 5 слоёв = 23,592,960 B; с раскладкой/копией
  K под max-pass и выравниванием units выделено **37,130,240 B** (5 слоёв × 16
  каналов × 98 units × 4736 B).
- Чтение `attn_ctx()` на полный ring: `NCH/2 * (2*A_HDRU +
  24*(nbk[0]+nbk[1])) * UNIT` = 8 × (4 + 192) × 4736 = **7,426,048 B/слой**,
  **37,130,240 B за один draft (7 токенов)** ≈ 5.3 MB на drafted token; плюс
  Q/header 133,120 B/слой и y read-back 399,360 B/слой.
- запись `attn_store()`: payload 432 B/голова/позиция = 3456 B/позиция/слой
  (17,280 B по 5 слоям), синхронизация units коалесцируется (`attn_flush`).

### 4.2 Нужен ли `plane4` только для target-кэша или для обоих

Разделяются две разные задачи:

- **Для самого `dflash2.xclbin` (драфтер)** нужен plane4 **только для
  собственного draft ring**, потому что target-attention glue-ядра в его
  runtime-пути не вызываются. Это уменьшит реально читаемый драфтером объём:
  2048 × 1088 B = 2,228,224 B/слой; ×5 = **11,141,120 B** (в 3.33 раза меньше
  37.13 MB; чтение за draft ~11.14 MB). Формат plane4 для `128x8`: 4 колонки,
  64 B кодов, chunk 2176 B (2048 codes + 128 rms), group 8704 B, key 544 B на
  плоскость, **1088 B/key K+V = 4.25 bit/element** (не 4.125 — это для DH=256).
- **Target-кэш** plane4 — отдельный и крупнейший выигрыш для decode/prefill/verify:
  SWA 1024 × 1088 = 1,114,112 B/слой (40 SWA slots = 44,564,480 B против
  209,141,760 B), global 32k = 35,651,584 B/слой (8 слоёв 285,212,672 B против
  1,244,545,024 B, 4.36×). Но это меняет decode/verify/prefill и движок, а не
  только `dflash2.xclbin`. Рекомендуемая последовательность: **Phase A** —
  plane4 draft ring в `dflash2_plane4.xclbin` (затрагивает только драфтер);
  **Phase B** — plane4 target KV в общих decode/verify/prefill ядрах и
  `inkling2_paged_kv.hpp`/`inkling2_fused.cpp` (dflash2 glue-путь при этом либо
  остаётся bf16-fallback, либо переводится тем же codec-ом, если один overlay
  должен обслуживать и target attention).

### 4.3 Какие exact файлы/ядра менять для `dflash2_plane4.xclbin`

Xclbin (обязательный минимум для draft ring):

1. `FLM_Xclbin/Inkling2/dflash2_layer/Makefile` + `makefiles/common.mk`,
   `makefiles/kernel.mk`: отдельный build-unit/дерево (по образцу
   `Qwen3_8/gated_attention_verify_plane4/Makefile`), `MODEL_TYPE`,
   `KERNEL_ARGS=-DPLANE4_KV`, `-I common/kernel`, чтобы не перезаписать
   базовый `verify.xclbin`/`rtp_addresses.txt`.
2. `FLM_Xclbin/Inkling2/dflash2_layer/iron/verify_aie.py`: `from tq4 import
   TQGeometry` / `TQGeometry(128, 8, rotary_dim=0)`, plane4 tile-типы и
   раскладка `a_wt`/ring, новые размеры/смещения DMA (A_CU/A_HDRU под plane4),
   RTP слоты и маршруты (`check_routes.py` перезапустить; сейчас
   `GLUE_A=9216`, `GLUE_B=3072`, `SC_BYTES=34688`, `TK=272`).
3. `FLM_Xclbin/Inkling2/dflash2_layer/kernel/decode_core.cc`: ветка
   `OP_ATTN = 13` драфтера — чтение plane4 codes+rms вместо bf16/bfp16 K и V^T
   units; декодирование 4-bit в регистры/bfp16 перед `mac_8x8_8x8T`;
   `Q forward WHT` и `O inverse WHT`; по возможности убрать дублирующую копию K
   для max-pass (`A_CU`: сейчас 2 header + 32 K + 4×16 K/V units = 98).
4. Новый `FLM_Xclbin/Inkling2/dflash2_layer/kernel/tq4_aie.h`: адаптер
   `geometry<128,16,8,8,4,0>`, `rope_geometry<128,0,16>`, include общего
   `common/kernel/tq4_aie_common.h`; при желании переиспользовать
   регистровый декодер из прототипа `verify_layer_plane4`.
5. Если target glue-путь тоже переводится на plane4 (Phase B):
   `dflash2_layer/kernel/glue.hpp` (`OP_ATTN=17`: запись/чтение/деквант
   records, WHT q/O, `wt` region layout), `host/host.cpp` (descriptors,
   reference, проверки), при необходимости `check_routes.py` (если меняются
   packet id).

Engine (`FLM_DLL/detail/inkling2_npu/`):

6. `speculate/dflash2_matmul.cpp/.hpp`: `a_wt` размер/раскладка plane4
   (2048 × 1088 B/слой и 5 слоёв = 11,141,120 B), `attn_store()` — упаковка
   K/V^T в plane4 chunks, `attn_ctx()` — новые unit/descriptor offsets,
   `b_attn` формула, выбор xclbin; `attn_flush()` под новые dirty-блоки.
7. `speculate/dflash2_draft.cpp/.hpp`: если host-reference/упаковка ring
   используется для проверки — те же plane4 раскладки; иначе host-reference
   остаётся fp32/bf16 эталоном (проверять против dequant plane4).
8. `inkling2_npu.cpp` (строки выбора xclbin `dflash2.xclbin`, ~613-614):
   выбор `dflash2_plane4.xclbin` через env/flag; `inkling2_host.hpp/.cpp`
   (геометрия `128x8`, `SWA=1024`, `SWA_RING=2048`) без изменения контракта
   verify/rollback.
9. При Phase B (target KV plane4) дополнительно: `inkling2_paged_kv.hpp`
   (новый `kv_fmt` + pack/unpack/rms slots), `inkling2_fused.cpp/.hpp`
   (`wt`/`gl` sizing, `RSS`/`RSG`, snapshot state), `inkling2_verify8.cpp`,
   `inkling2_host.cpp/.hpp`, `inkling2_npu_attn.hpp`, Xclbin
   `Inkling2/decode_layer`, `Inkling2/verify_layer`,
   `Inkling2/prefill_attention` (общий `tq4_aie.h`, plane4 descriptors).
10. Тесты/интеграция: `tools/dflash2_spec_run.cpp`,
    `tools/inkling2_e2e_run.cpp`, `tools/dflash2_mm_probe.cpp`, новый host
    тест упаковки/декванта draft ring; `FLM_Xclbin/build_units.json`,
    `kernel_assignment.json/.md`, `rtp_addresses.lock.txt`; shipped
    `src/xclbins/...` — только через devkit-swap flow, руками не править.

Риски/узкие места:

- **Program memory 16 KiB/core**: `decode_core` уже 14768 B (базовый
  `verify_layer` `decode_core` 14624 B); WHT + декодер + PV в `OP_ATTN=13`
  легко выйти за 16 KiB, как случилось с первым прототипом `glue_up`
  (20064 B -> overflow). Нужно держать регистровый декодер компактным/minimize.
- bfp16 MMUL `mac_8x8_8x8T` требует bfp16ebs8, поэтому plane4 → bfp16
  expansion остаётся в горячем цикле; выигрыш — в памяти/DMA, не в арифметике.
- V в plane4 key-major, а draft kernel ждёт V^T tiles — нужен transpose/иной
  порядок накопления.
- Нужно согласовать host paged KV, verify/prefill и engine state; молчаливый
  mismatch формата даёт мусор/hang (как отмечено в `AGENTS.md`).
- `TQ4/plane4` требует Peano (Chess запрещён), `ATTN_G == 1`; MAX_L кратен 16
  (2048 и 1024 подходят); `UNIT=4736` остаётся контейнером, plane4 payload
  упаковывается в него плотнее.

## 5. Артефакты

- Изменены/добавлены в ветке `tq4-inkling2`:
  - `flm-dev-kit/FLM_Xclbin/common/kernel/tq4_aie_common.h`
  - `flm-dev-kit/FLM_Xclbin/common/iron/tq4.py`
  - `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_sim_test.cpp`
  - этот отчёт
- Изолированные артефакты прототипа (вне репозитория):
  - `/tmp/opencode/verify_layer_plane4/` (исходники + `build/` ELF/MLIR)
  - `/tmp/opencode/base_verify_layer/` (базовая копия для сравнения)
  - `/tmp/opencode/verify_layer_plane4.patch` (diff прототипа)
  - `/tmp/opencode/inkling2_plane4_sim_test` и логи прогонов
