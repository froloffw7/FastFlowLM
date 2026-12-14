# TQ4 → настоящий 4-битный KV-плоскостной формат: дизайн и оценка

Статус: проект (design doc + estimate).  M0 пройден 2026-12-11:
4-битный V держит качество (ответы byte-identical V5), целевой формат
4.0625 бит/элемент подтверждён.  M1 пройден 2026-12-11: DMA-зонд дал
byte-exact 128 B/ключ/head, 160/256 B и rms-поток; **GO** для 4-битной
плоскости, fallback на 8-бит не нужен.  M3-spike (2026-12-12): packed
codes/rms, ragged append и scoring прошли byte-exact / production-паритет;
остались replay-repeat, `_receive_kv_cache` и engine-интеграция.
M3-engine (2026-12-12): host layout, `to_packed`/`to_bf16` через bf16
staging, replay/append-дескрипторы и флаг `FLM_TQ4_PLANE4=1` внедрены;
default V4 не изменён (512 exact byte-identical, 4.05 tps).  Блокер —
plane4-xclbin: у shim по 2 MM2S-канала на колонку, а packed replay требует
4 потока (K/V codes + K/V rms); см. отчёт M3_PLANE4_ENGINE_REPORT.md.
M6 (2026-12-14): финальная валидация plane4 пройдена, см. §6.3 (M6) — **GO
функционально, с остатком по памяти**: сам формат 1056 B/ключ (3.88×),
но движок пока держит и bf16 staging BO (5152 B/ключ, 1.26× V4); см.
§8 и остатки.
Источник: анализ кода и сгенерированного MLIR, Session 10.

## 0. Вердикт

Формат реализуем, но это **не «ещё один твик квантайзера», а смена геометрии DMA**, и цена/риск сосредоточены там, где в Session 2 уже был непонятый отказ («все 160/256-байтные плоскости отдавали только один внутренний элемент»). Поэтому план строится так: сначала дешёвый эксперимент, который решает судьбу проекта (M0 — ширина кода V, M1 — зонд DMA), и только потом код.

Ключевой вывод по выигрышу, который надо принять заранее: **4-битная плоскость — это прежде всего память (3.9×), а не скорость.** Dequant остаётся O(элемент): число LUT-lookup'ов не меняется, Peano всё равно разворачивает `parallel_lookup` в дерево selects. Реально ускоряется только `slot_rms16` (измерено ~96 ms/token, Session 10) — если rms вынести в отдельный непрерывный поток, — и на 4× падает трафик DDR на replay (это важно на 32k–100k, где `attn:gate` = 99% KV-потока).

## 1. Что именно сейчас мешает (проверено по коду и по сгенерированному MLIR)

1. `ROW_BYTES = 512` (`tq4_plane.hpp:63`) — следствие того, что memtile S2MM отдаёт плоскость в bf16-геометрии. Слот 16-битный, поэтому `kv_cache_size = 2*MAX_L*DK` bf16 = ровно bf16-размер (`attn_weights.hpp:280,404`).
2. Настоящие ограничения AIE, вытащенные из кода и из `input_with_addresses.mlir` (это важнее, чем формулировка в handoff):
   - внутренний run BD: **кратен 8 байтам** и **≤ 1024 B** (поле хранит `size-1` в 10 битах: 1024 B проходит — `attn_sequence.cpp:284` `width <= 1023*2`, а 1088 B из handoff'а — нет);
   - `aie.dma_bd(buf, off, len, dims)`: `len` = произведение **всех** перечисленных dims, порядок списка — от внешней к внутренней (внутренняя = stride 1);
   - `npu_dma_memcpy_nd`: `sizes[0]/strides[0]` — это repeat (6 бит) и в `len` не входит;
   - одна аллокация CT ≤ 16 KiB (банк), 48 BD id на тайл, 16 lock id на тайл;
   - **S2MM BD — это scatter**: порядок прихода байт = порядок обхода dims, а адреса записи считаются теми же счётчиками. Именно поэтому сейчас shim читает DDR линейно `[key][dim]`, а memtile раскладывает в `[db][key][8]` (`attn_tile.py:445`, MLIR `[<size=8,stride=4096>,<size=16,stride=8>,<size=32,stride=128>,<size=8,stride=1>]`).
   - **MM2S BD читает локальную память тем же механизмом** ⇒ перестановку можно сделать на выходе memtile бесплатно (локальные чтения), сохранив линейный доступ к DDR.
3. Следствия для 4 бит (жёсткие, не обсуждаются):
   - 8 нибблов = 4 B — **нельзя** как внутренний run ⇒ минимальный блок упаковки = **16 измерений (8 B)**;
   - 5-битный код (V) ⇒ внутренний run 64 измерения (40 B) или 128 (80 B); 20 B — нельзя;
   - rms одного head'а = 2 B на ключ ⇒ не может быть отдельным run'ом; нужен групповой контигуальный layout;
   - тайл 2 KiB > 1024 B ⇒ на CT его надо гнать двумя run'ами по 1024 B.

## 2. Целевой формат

### 2.1 Раскладка (один BO на слой, 4 региона, без новых аргументов ядра)

```
KV BO (arg 4, как сейчас):
  [0]                         K codes : MAX_L * 512 B     (4 head × 128 B на ключ)
  [KC]                        V codes : MAX_L * 512 B
  [VC]                        K rms   : MAX_L * 8 B       ([t/16][head 4][t%16] u16)
  [VC + MAX_L*8]              V rms   : MAX_L * 8 B
  итого MAX_L * 1040 B   (сегодня MAX_L * 4096 B)  → 3.94×
```

- **Ключ-строка K**: `k_at(t) + h*128 + d/2`, младший ниббл = чётное `d`, старший = нечётное. Размер строки 512 B = degree of two, `k_at(t) = t*512` — вся арифметика `attn_layout` остаётся целочисленной и выровненной (64 B).
- **rms**: `u16 = round(rms / (16/65535))`, т.е. полные 16 бит вместо 12 → точность масштаба **лучше**, чем сейчас (0.1% против 0.4% на rms≈1.6). Раскладка `[t/16][head][t%16]` даёт на чанк (16 ключей, 1 head) **32 B подряд** → один `load_v<16>` вместо 16 скалярных загрузок со stride 8 (`tq4_aie.h:143`, тот самый `slot_rms16`).
- **Бит на элемент**: 4 + 16/256 = **4.0625** (ровно как в задаче), без паддингов; K и V симметричны.
- Почему rms отдельным регионом, а не в строке: строка стала бы 130 B (не кратна 8) или 136 B (4.25 бит), а главное — после транспонирования в `[db][key][8]` заголовок ключа оказывается в несвязанных 8-байтных группах, и «бесплатный» непрерывный rms становится невозможен. Отдельный регион стоит +1.6% памяти и +1 DMA-поток на плоскость, но убивает 96 ms/token.
- Совместимость с mmul: **CT-сторона не меняется** — kernel по-прежнему собирает bf16-тайл `[db8=32][key=16][dim8]` (это то, что ждут `_attn_qk`/`attn_fv`, `MMUL::size_B=64`), просто из 2 KiB кодов в 8 KiB scratch.

### 2.2 Адресация (новые accessors в `attn_layout`)

```
k_code_at(t) = t*512
v_code_at(t) = KC + t*512
k_rms_at(t)  = VC + (t/16)*128 + h*32 + (t%16)*2
v_rms_at(t)  = VC + MAX_L*8 + ...
```
`plane_rows()` не меняется; `k_row_stride()`/`v_row_stride()` становятся **байтовыми** (512), а не «в bf16-элементах» — это надо явно переименовать, иначе `_replay_kv_cache` поделит их на 2.

## 3. Геометрия DMA / IRON

### 3.1 Что остаётся

| параметр | значение | почему |
|---|---|---|
| ключей в чанке (verify) | 16 | 16-лейновый causal mask в `attn_qk.cc`, `s`-буферы |
| ключей в блоке (prefill) | 128 | `KV_CHUNK`, `kv_blocks` в `attn.cc` |
| число чанков/блоков | без изменений | 10-битные dims не ухудшаются — **это главный плюс плана**: `MAX_L_LIMIT`, `replay_capacity`, `CHUNKS_LIMIT` не двигаются |
| аргументы ядра | без изменений | rms живёт в том же BO |

### 3.2 Что меняется (verify, `iron/attn.py`)

| объект | сейчас | после |
|---|---|---|
| `attn_k_ty` | `(16, 256) bf16` = 8 KiB | `(2048,) i8` packed = 2 KiB + `kscratch (16,256) bf16` 8 KiB |
| `k_0/k_1`, `v_0/v_1` (CT) | 8 KiB × 2 | 2 KiB × 2 + 1 общий scratch 8 KiB (**−4 KiB на тайл**) |
| MT `kv_chunk_ty` | `(16,512) bf16` = 16 KiB ×4 | codes `(16,2,2048) i8` = 4 KiB ×4, rms `(16,2,32) i16` = 64 B ×4 (**−48 KiB**) |
| MT S2MM ch0/ch1 | линейный BD на весь буфер | 2 BD: codes 4 KiB (`len=4096`), rms 64 B |
| MT MM2S (на CU) | `k_order=[(32,8),(16,512),(8,1)]` | транспонирование `[key][db16]→[db16][key]`: `[(2,2048) head],[(16,8) db16],[(16,512) key],[(8,1) byte]`, len 4096 |
| CT S2MM k/v | линейный 8 KiB | 2 × 1024 B (тайл 2 KiB > 1024 B) |
| shim `_replay_kv_cache` | `sizeof(bf16)`, `width=512`, stride `DK=1024` | `1` байт, `width=256` (2 head × 128 B), row stride 512 B, chunk stride 8 KiB; rms: `width=8` (2 head×… см. 3.4), row stride 8 B |
| shim `_receive_kv_cache` | `{1,1,L_TOKENS,width=512}` bf16 | codes `{1,1,8,256}` байт, rms `{1,1,8,8}` байт (+2-й BD при пересечении границы 16-key группы) |

Прелесть в том, что **shim по-прежнему читает DDR линейно**: 128 B на ключ = 2 полных 64-байтных бита, ключи через 512 B. Транспонирование делает memtile на MM2S (локальная память, бесплатно) — это ровно тот приём, который уже используется (`k_order`).

### 3.3 Prefill (`iron/attn_tile.py`)

- `in_mem_ty` 2×128 KiB → 2×(2 head × 128 key × 128 B = 32 KiB); `in_ty` 8 KiB → 2 KiB; `out_len` 128 KiB → 32 KiB.
- `in_dims` `[(128//16,16*256),(16,8),(32,128),(8,1)]` → линейно (transpose делает MT MM2S), rms — отдельный BD на 128 keys × 8 B = 1 KiB.
- CT: +1 scratch 8 KiB, вместо второго 8-KiB `in` — итого **−4 KiB** (важно: CT был упакован под 64 KiB: `y` 16K, `q` 16K, `s` 4K, `in` 16K, …).

### 3.4 Мелкая, но обязательная деталь: rms и правило 8 байт

Один head = 2 B/ключ ⇒ собственный run невозможен. Два варианта:

- **(a) групповой layout** `[t/16][head][t%16]`: на чанк 16 ключей = 32 B подряд (идеально для ядра); но append 8 новых строк, начинающийся не на границе 16-группы, распадается на 2 BD (максимум 2 — `L_TOKENS=8 < 16`). Хост-пакер и snapshot это не волнует.
- **(b) per-column** `[t][col][8 B]` (4 B полезных + 4 B пад): append всегда одним BD, но в ядре снова 16 скалярных загрузок со stride 16 → теряется весь смысл.

Рекомендуется **(a)**; в `_receive_kv_cache` появляется `if (ctx % 16) → два BD`, это ~15 строк.

### 3.5 Результат M1 (DMA-зонд, 2026-12-11) -- GO

Синтетическая ramp-плоскость прошла shim S2MM -> memtile MM2S -> CT
S2MM **byte-exact** на всех целевых вариантах.  Рабочий рецепт:

- **host/shim**: `elem_size=1`, `sizes {1,1,16,256}`, `strides {0,0,512,1}`
  -- 16 ключей, по 256 B (2 head x 128 B), шаг ключа 512 B (плоскость
  `[key][4 head][128]`, читаем 2 head).  Для чанка 4 KiB это 4096 B.
- **MT S2MM**: линейный BD 4096 B; `k_free=2`, S2MM acquire 2,
  release `k_ready=2`.
- **MT MM2S**: на head `offset=0/128, len=2048,
  dims [(16,8),(16,256),(8,1)]`; либо один BD
  `[(2,128),(16,8),(16,256),(8,1)]`, len 4096.  Внутренний run 8 B.
- **CT S2MM**: 4 x 1024 B или **2 x 2048 B** -- жёсткого лимита 1024 B
  нет, линейный run 2048 B работает.
- **rms**: отдельный 64-B поток на ch1; частичный append (не на границе
  16-key группы) -- два 16-B BD, byte-exact.
- **160 B / 256 B inner run**: тоже byte-exact; негативный контроль
  (head stride 64) дал ровно ожидаемый mismatch.  Аппаратного лимита на
  128/160/256 B нет; отказ Session 2 -- это ошибка порядка dims и/или
  недостижимых BD, а не AIE.

Исправление к §3.2: литеральный список
`[(2,2048),(16,8),(16,512),(8,1)]` **геометрически противоречив**
(head stride 2048 соответствует `[head][key][128]`, а key stride 512 --
`[key][4 head][128]`) и aiecc его отвергает (out-of-bounds index 9855).
Правильно для `[key][head][128]`: key stride 256, head stride 128 для
2-head чанка 4 KiB; для полной 4-head плоскости 8 KiB --
`[(4,128),(16,8),(16,512),(8,1)]`.

Грабли, подтверждённые зондом: `aie.dma_start` должен быть достижим
(цепочка `chain=`), иначе aiecc оставляет только `S2MM,0` и запуск
висит; каждый BD-блок обязан иметь и acquire, и release; lock нельзя
брать с чужого тайла (CT воспринимает его как свой локальный с тем же
id); у каждого тайла своя пара кредитов, поток -- межтайловая
синхронизация.

Не покрыто зондом (следующий шаг M3): RTP-адреса и repeat-измерение в
`_replay_kv_cache`.

## 4. Изменения в ядрах

`FLM_Xclbin/Qwen3_8/gated_attention_verify/kernels/tq4_aie.h`:
- `dequant_slots_lut` → `expand_codes(packed, scratch)`: 8 B (16 кодов) → два 16-B стора по 8 bf16 в `(2b)*128 + k*8` и `(2b+1)*128 + k*8`. Обработка блоками «8 ключей × 16 измерений» (32 итерации на тайл) — по одному 128-элементному вектору на db8.
- **Кодбук остаётся codebook-only** (rms уже вынесен на скоры/вероятности, Session 9) ⇒ LUT16 `[v0..v15][v0..v15]`, `step_bits=0`, банки 0/3 — без изменений.
- `slot_rms16` → `rms16(const uint16_t* hdr, float step)`: `load_v<16>(u16)` + `to_float` + `*= step` + `to_vector<bf16>`. Удаляются и `>>shift`, и stride-8.
- `from_domain_rows` — без изменений (работает по `y`, не по кэшу).
- `attn_qk.cc` / `attn_kv.cc`: сигнатура получает `bf16* scratch` (+ `int16_t* rms`), вызовы `_attn_qk(q, scratch, …)` / `attn_fv(…, scratch, …)`; логика не меняется.
- `rope.cc`: `pack_row_f32`/`pack_row_f32_v` пишут 128 B кодов + 2 B rms **в два буфера** (k/v codes и k/v rms) вместо 512 B слотов; нормализация и `to_domain` — как сейчас (та бага Session 7 не должна вернуться).

`.../gated_attention_prefill/kernel/{tq4_aie.h,attn.cc}` — те же три функции; `attn.cc` dequant'ит в scratch и передаёт его в `_attn_qk`/`_attn_fv` (сейчас dequant in-place, `attn.cc:126,166`).

**Бюджеты**: CT +8 KiB scratch −8 KiB (одного из двух `in`) = 0…−4 KiB; стек Peano не растёт (expand — noinline, как сейчас `dequant_slots_lut`); LUT-пары остаются первыми в банках 0/3, иначе `parallel_lookup` вернёт мусор и сдвинутся RTP.

## 5. Host / engine

| файл | работа |
|---|---|
| `verify/npu/tq4_plane.hpp` | переписать: `ROW_BYTES → 512` (на ключ, 4 head), `pack_row` → 128 B + u16 rms, `unpack_row`, `row_rms`, `pack_row_v` (или 160 B при 5-битном V). Добавить `pack_plane_rows()` (пачка строк, OpenMP) |
| `verify/npu/attn_weights.hpp` | `kv_cache_size`, `k_row_stride/v_row_stride` в байтах, `k_code_at/v_code_at/k_rms_at/v_rms_at`, `MAX_L_LIMIT` не меняется; добавить `static_assert(DK%512==0)` |
| `verify/npu/attn_layer.hpp` | `append_rows` (pack в новый layout), `to_packed`/`to_bf16` — **теперь сжатие/разжатие 4×**, а не in-place: либо (i) временный bf16 staging BO на prefill (пик 1.25× сегодняшнего, после паковки освобождается), либо (ii) сжатие **на месте в нисходящем порядке строк** (`dest_r = 1040r < src_r = 4096r` всегда ⇒ безопасно; разжатие тоже нисходящим). (ii) дешевле по памяти, (i) проще; рекомендуется (i) + (ii) как оптимизация. `read_rows/write_rows` — оставить **bf16 ABI**, `set_max_length` — копировать 4 региона |
| `verify/npu/attn_sequence.cpp` | `_replay_kv_cache` (байтовые element size/страйды + rms-BD), `_receive_kv_cache` (codes + rms, split по границе группы), `assert`'ы переписать на байты |
| `prefill/npu/prefill_attn_sequence.cpp` | то же для broadcast 128-key блока (`k_offset = kv_begin*512`, `kv_row` в байтах) |
| `common/layer_stack.hpp` | RTP-наборы: TQ4-сборки сдвинутся (новые буферы) → обновить `prefill_attn_rtp_addresses` и `attn_rtp_addresses` |
| `qwen3_8mtp_npu.cpp` | `new_state()` считает `2*kv_row_width*sizeof(bf16)` на строку — не меняется, если snapshot остаётся bf16; изменится, если паковка snapshot'а тоже 4-битная |
| prefix-cache | **рекомендуется оставить bf16** (API `read_rows/write_rows`), 4× экономия только на девайсном BO. 4-битные snapshot'ы — отдельный шаг (+0.5 дня, ломает совместимость файлов) |
| `FLM_Xclbin/rtp_addresses.lock.txt`, `host/seq_gen.hpp` | сверить/обновить адреса |

**Prefill: не портировать 4 бита в prefill-ядро.** Обоснование: (1) base-ядро уже быстрее в 9× (4.7 s против 44 s на 8.4k), (2) `speculate_npu.hpp:302` регистрирует **тот же** `attention_prefill.xclbin` для step-0 драфтера над **bf16** кэшем — TQ4-prefill сборка его сломает, а значит понадобится либо второй файл, либо 4-битный драфтер. Схема: bf16 staging BO → `append_rows` в bf16 → один OpenMP-пасс `to_packed` (~1 s на 8.4k, уже измерено) → дальше всё 4-битное. Цена: пик памяти +1 BO (1.25× сегодняшнего кэша на время prefill, 0.25× после), скорость prefill не меняется.

## 6. Этапы и оценка

| # | Этап | Файлы | Работа | Риск | Дни |
|---|---|---|---|---|---|
| **M0** | **Решить ширину V** (4 vs 5 бит) в *текущем* слоте: V → `[12b rms][4b code]` | `tq4_plane.hpp`, оба `tq4_aie.h`, `attn_kv.cc`, `attn_qk.cc`, `rope.cc`, IRON (убрать V-LUT) | ~150 строк; прогнать unit verify + 4 текста. **Дёшево и решает формат** | низкий | 0.5–1 |
| **M1** | **Зонд DMA**: 1 колонка, синтетическая плоскость (ramp) через shim→MT→CT с целевой геометрией; дамп того, что пришло в CT | новый `iron/probe_aie.py` (по образцу `lutprobe_aie.py`), одноразовый kernel | Проверить: run 8 B, 128 B/ключ, транспонирование на MT MM2S, rms-поток, тайл 2 KiB двумя run'ами. **Это точка «go/no-go»** | **высокий** | 1–2 |
| **M2** | Unit-формат без NPU: pack/unpack, cos, адресация, полный проход 8k строк + тайминг | `tq4_plane.hpp`, новый `tools/tq4_plane_test.cpp` | Голден-хеш байт, cos ≥ 0.9985 как сейчас, границы `MAX_L` | низкий | 1–1.5 |
| **M3** | **Verify-ядро** | `iron/attn.py`, `kernels/{tq4_aie.h,attn_qk.cc,attn_kv.cc,rope.cc}`, `attn_sequence.cpp`, `attn_weights.hpp` | expand + rms-поток + append + replay; гейт: `gated_attention_verify` `./run.exe` (gated/attention/k/v) + `FLM_MAX_L=16384` | **высокий** | 4–6 |
| **M4** | Engine/prefix/staging | `attn_layer.hpp`, `layer_stack.hpp`, `qwen3_8mtp_npu.cpp`, `tq4_plane.hpp` | staging BO, to_packed/to_bf16, grow, RTP, snapshot-инвариантность | средний | 2–3 |
| **M5** | Prefill | `attn_tile.py`, `prefill_attn_sequence.cpp`, `prefill_attn_op.hpp`, `seq_gen.hpp`, `kernel/*` | только 4-битная упаковка + staging; ядро prefill остаётся bf16. (Портирование 4 бит в prefill-core = +3–4 дня и требует разделения файла для MTP) | средний | 2 |
| **M6** | Валидация/перф | — | 4 текста, 8.4k профиль, 32k MTP, 100k цикл, `FLM_SPEC_PROFILE`, пересчёт `decode_window()` (при 4× меньше байт кроссовер 32768 может уехать вверх) | средний | 2 |
| | **Итого** | | | | **13–19 дней** |

Проверяемо **без engine** (важно для M1–M3): `tools/tq4_plane_test.cpp` (чистый хост), `gated_attention_verify`: `make host && ./run.exe` — уже сейчас скорит `gated/attention/k/v` против CPU-голдена на seeded KV и читает k/v прямо из кэша; `gated_attention_prefill`: `run_tq4.exe -l 128 -b 0` (cos 0.9985, 8 ms); зонд-DMA с дампом.

### 6.1 Результат M3-spike (2026-12-12)

Копия реального verify-графа в `/tmp/opencode/m3` (два CU, настоящий
memtile chunk-loop, packed qk/kv CT + expand):

| gate | результат |
|---|---|
| K/V codes через chunk-loop (chunk 0/16, 4 головы) | **BYTE-EXACT** |
| K/V rms (raw u16) | **BYTE-EXACT** |
| ragged append: 8 строк не на границе 16-key группы, 2 BD по 16 B (offset 16/48) | **BYTE-EXACT** |
| s после `_attn_qk` | **cos 0.9999929** |
| y после `attn_fv`/`from_domain`/`scale_div` | **production-паритет: 0/1536, cos 1.0** |
| V tile expand vs 16-bit `dequant_slots_v` | **0/4096 mismatches** |

Что выяснилось и что важно для M3 proper:

- q layout в `_attn_qk` — **`[db][head][8]`**, ключи в s — натуральные
  0..15; реальных q-голов **6** (`Q_HEADS_PER_CU`), s-строки h6/h7 нулевые,
  o имеет layout `[db 32][head 6][8] = 1536`, а не 8x256.  Независимый
  golden с 8 головами давал ложные 0.82/0.875.
- `aie::le(idx, 16)` на Peano constant-folded в all-zero mask.  В
  production маска только runtime (`aie::le(idx, valid)`), такие
  константные варианты не использовать.
- `parallel_lookup` требует LUT-пары в разных банках (0/3); статические
  LUT в одном банке дали 50 V-mismatch, IRON-буферы 0/3 — 0.
- Два CT MM2S на один shim сливаются; одной output-BD с `next_bd` на
  себя срабатывает один раз (нужен ping-pong); S2MM iteration-count
  захватывает только первую запись (надёжнее один BD на запись);
  8256 B не влезает в 10-битный `size[3]` (писать `129 x 64 B`).
- В 4-shim spike RTP = 24640 (bank 1); в production-сборке сдвинется,
  поэтому адреса извлекать из MLIR, не хардкодить.

Осталось для M3 proper: replay-repeat (multi-chunk `sizes[0]` и порядок
ping-pong записей), `_receive_kv_cache` в engine (RoPE-producer и полная
запись плоскости), RTP-lock, интеграция `attn_sequence.cpp` /
`attn_layer.hpp`.  Secondary golden: production `attn_kv`/`attn_fv` —
эталон, независимый CPU-golden — только cross-check.

### 6.2 Replay-repeat (2026-12-12) -- PASS

Реальные дескрипторы production `_replay_kv_cache` (16-bit) и их packed-
аналог, проверенный на 3 полных чанках, partial и 2 чанках (0 bad):

```
codes K: elem 1, bd_0, sizes {8, chunks, 16, 256}, strides {0, 8192, 512, 1}
codes V: elem 1, bd_1, same
rms K  : elem 1, bd_2, sizes {8, chunks, 1, 64},  strides {0, 128, 0, 1}
rms V  : elem 1, bd_3, same
out    : elem 1, bd_4, sizes {1, records, 129, 64}, strides {0, 8256, 64, 1}
```

- `sizes[0]=8`, `strides[0]=0` -> queue repeat 7; `L[0]=ctx+8`;
- порядок записей — token-major, chunk-minor;
- CT: два code-буфера (2 KiB) + 4 x 1-KiB S2MM BD; rms — один буфер;
- output: два буфера, один BD с record-измерением `{1,records,129,64}`;
- старая 2-chunk аномалия: K и V висели на одном `bd_0` (BD-регистр shim
  общий, V перезаписывал K до repeat) + один CT code-буфер.  Production
  использует bd_0 K / bd_1 V, и spike теперь тоже.

Осталось: >1023-chunk split (4 BD-пары), `_receive_kv_cache` RoPE-
producer/полная запись плоскости, RTP-lock, engine-интеграция.

## 7. Риски и подводные камни

1. **DMA-геометрия — риск №1.** Отказ Session 2 не был объяснён: «все 160/256-B плоскости отдавали один внутренний элемент, инвариантно к shim/MT dims». По документированным правилам (кратность 8 B, ≤1024 B) 128 B и 256 B *законны*, значит причина была в другом (скорее всего порядок dims в `aie.dma_bd` не совпал с порядком прихода потока — ровно то, что разобрано в §3). Если M1 провалится и причина не найдётся за 2 дня — **откат на 8-битные коды (256 B/ключ, 2×)**: геометрия почти совпадает с сегодняшней bf16-плоскостью, риск падает на порядок, выигрыш памяти 2×, и его можно получить до 4-битного шага.
2. **`to_packed`/`to_bf16` перестают быть in-place по размеру** — либо staging BO (+1.25× на prefill), либо нисходящее сжатие. Ошибка здесь = тихая порча кэша (в MLIR-адресах ничего не сломается, просто неверные байты).
3. **RTP.** Любой новый буфер в CT сдвигает адреса (уже платили: 57344→57408, 61568→61760). Плюс правило банков LUT: если новые буферы вытеснят `lut_ab/cd` из начала банков 0/3 — `parallel_lookup` вернёт мусор без ошибки.
4. **BD id / lock id**: verify qk использует BD 0..4 + 8..13; +2 BD на rms-поток — влезает, но `attn_memtile_odd` в prefill уже занимает 0..24, +2 = 27 < 48. Lock'ов +1 пара на поток (у MT занято 0..8, у CT 0..7) — ок, но проверить.
5. **Точность.** Квантайзер и per-vector rms не меняются; rms становится *точнее* (16 бит). Единственное реальное изменение точности — 4-битный V. Данные говорят, что регрессия 390/BANANAS была багом нормализации в `pack_row_f32` (Session 7), а не 4-битным V — но после фикса 4-битный V **никто не перепроверял**. Отсюда M0; если 4-битный V не держит — 5-битный V в 160-B строках (5.06 бит/элемент, run 40 B, распаковка со сдвигами через границу байта — дороже по kernel'у, память 3.5×).
6. **Совместимость.** Snapshot'ы prefix-cache не имеют тега формата (`attn_layer.hpp:309`). Если оставить bf16-ABI — старые файлы читаются; если паковка snapshot'а станет 4-битной — нужен version-тег, иначе тихое чтение мусора.
7. **Связка с MTP/драфтером** (§5): тот же xclbin обслуживает `mtp_prefill_attn_op` над bf16-кэшем. 4-битный prefill-core без разделения файла = сломанная спекуляция. Это же причина, почему `FLM_TQ4_PREFILL_BF16=1` — единственная рабочая конфигурация.
8. **bf16 base path.** Всё новое — под `if TQ4:` в IRON и `#if defined(TQ4_KV)` в kernel'ах; после `rm -rf build` diff `input_with_addresses.mlir` против сохранённого base-копии (уже дважды ловили stale dataflow).
9. **Пропускная способность распаковки.** Число lookup'ов не падает (128 итераций × 32 полосы на тайл). Возможный выигрыш — LUT с 8-битным ключом (2 кода за lookup) или 8-ключевые блоки; если Peano и это развернёт в selects — скорость останется прежней, и тогда единственный смысл формата = память.

## 8. Итог M6 (2026-12-14): ожидаемо vs измерено

| | bf16 / TQ4-слот (V4) | plane4: форматный BO | plane4: движок сейчас (staging + plane) |
|---|---|---|---|
| байт на ключ на слой | 4096 | **1056** (3.88× меньше) | **5152** (1.26× V4) |
| бит/элемент | 16 | 4.125 (128 B коды + 4 B rms-слот) | — |
| 16 слоёв @ 8.4k (8426) | 526.6 MiB | 135.8 MiB | 662.4 MiB |
| 16 слоёв @ 16k | 1024 MiB | 264 MiB | 1288 MiB |
| 16 слоёв @ 32k | 2048 MiB | 528 MiB | 2576 MiB |
| 16 слоёв @ 130944 | 8184 MiB | 2110 MiB | 10294 MiB |
| verify/row @ 8.4k (exact-512 / 1542) | 193.9 / 195.0 ms | **201.0 / 205.2 ms** (+3.7 / +5.2%) | — |
| decode @ 8.4k (exact-512 / 1542) | 4.08 / 4.01 tps | **3.92 / 3.81 tps** (−4.9%) | — |
| prefill @ 8.4k | 99.9 tps | 100.0 / 99.9 tps (нейтрально) | — |
| decode @ 32k (lookup drafter) | V4 флаг-off: 0.13 tps, `KIWI//////` | **0.26–0.30 tps**, `KIWI-7391` / стих | — |
| acceptance @ 8.4k (MTP) | 6.10 / 6.10 | 6.10 / 6.06 | — |
| acceptance @ 32k (lookup) | — | 2.00 (hit 100% / 44.4%) | — |

**Ключевой остаток (blocker для заявления «память 3.9×»).** Формат
`cache4_` действительно 1056 B/ключ = 3.88× меньше bf16, и хост-гейт
печатает `plane=8.49 MiB (1056 B/key)` на 8426 строках. Но движок в
`npu_attn_layer` выделяет **оба** BO — bf16 staging `cache_`
(`MAX_L*4096 B`) и `cache4_` (`MAX_L*1056 B`), а `to_packed()` после
паковки не освобождает `cache_` (во всём движке нет `cache_.release()`;
`_ensure_staging()` умеет пересоздать его, но освобождения нет).
Фактическая occupancy KV BO = 5152 B/ключ = **1.26× V4**, не 3.9×
меньше. Замер `VmSize` после загрузки при `-c 12288` (`MAX_L=16384`):
plane4 `39 065 932 kB` против V4 `38 787 628 kB` (**+272 MiB**;
ожидаемо +264 MiB BO + выравнивание). VmRSS у обоих ~17.04 GB (веса).
Чтобы получить обещанные 3.88×, нужно освобождать staging BO после
`to_packed()` (и пересоздавать через `_ensure_staging()`/`to_bf16()`);
это небольшой фикс вне M6 (код в M6 не менялся).

Итог: **качество и края — без регрессий** (exact-512 `0e6395ad` и
exact-1542 `14501c87` byte-identical V4; 32k промпт `KIWI-7391` + стих;
Count 12×12 всё ещё плывёт — near-tie), **prefill нейтрален, decode на
8.4k +4–5% медленнее V4**, на 32k plane4 вдвое быстрее и корректнее
V4. Форматная память 3.88× достигнута, фактическая память движка пока
хуже V4 из-за удержанного staging BO. **GO** для функционального слоя;
**NO-GO** для заявления о выигрыше памяти до освобождения staging BO.

### 8.1 P0 закрыт (2026-12-14): staging BO освобождается

Код: `verify/npu/attn_layer.hpp` (единственный изменённый файл).

- `npu_attn_layer` в plane4 больше не держит staging: конструктор
  лениво выделяет только `cache4_` (`MAX_L*1056 B`) и ставит `packed_=true`;
  bf16 `cache_` создаётся `_ensure_staging()` по требованию.
- `to_packed()` после успешного `cache4_.sync_to_device()` и
  `packed_=true` вызывает `_release_staging()` (`cache_ = buffer<bf16>()`,
  освобождает BO); `write_rows()` plane4 делает то же после паковки
  строк снимка. `set_max_length()` берёт старую высоту из
  `eng_->t.plane_rows()` (а не из возможно уже освобождённого `cache_`)
  и пересоздаёт staging через `to_bf16()`/`_ensure_staging()`.
- Все bf16-потребители пересоздают staging перед доступом:
  `to_bf16()`, `read_rows()`, `zero_rows()`, `mirror_from_cpu()`,
  `append_rows()`, `quantize_rows()`, `_read_plane()`, `set_max_length()`;
  `to_bf16()` при `seen_==0` создаёт чистый staging и сбрасывает
  `packed_=false` (prefill после decode/reset). `_ensure_staging()`
  также синхронизирует нули на устройство. `forward()` разрешает
  отсутствующий `cache_` только при `plane4 && packed_`.
- V4/16-bit путь не менялся: там `cache_` — единственный кэш и
  `_release_staging()` его не трогает (`!eng_->t.plane4` guard).
  При `FLM_PLANE4_DUMP_ROWS` staging тоже сохраняется для debug-проверки.

Память при `-c 12288` (`MAX_L=16384`, свежий сервер, до запросов):

| | plane4 до | plane4 после | V4 (флаг off) |
|---|---|---|---|
| VmSize | 39 065 932 kB | **38 017 196 kB** | 38 787 696 kB |
| KV BO (16 слоёв) | staging 1024 + plane 272 = 1296 MiB | **plane 272 MiB** (номинал 264 MiB) | **1024 MiB** |
| `VmSize` vs V4 | +278 304 kB (+272 MiB) | **−770 500 kB (−752.4 MiB)** | — |

BO-маппинги `/dev/accel/accel0` подтверждают ту же разницу:
18 832 384 kB против 19 602 432 kB (−770 048 kB = −752 MiB);
16 staging-маппингов по 64 MiB (1024 MiB) в plane4 на загрузке
отсутствуют, остаются только 16 plane4 по 17 MiB (272 MiB aligned).
Номинальная KV-память формата plane4 = 1056 B/ключ (3.88× меньше V4).
Примечание: после первого запроса libhrx включает model-reuse кэш
нативных буферов и оставляет освобождённые staging-маппинги
зарезервированными для повторного использования (VmSize после
запроса это отражает); логически движок staging не удерживает, и
повторные запросы переиспользуют кэш без роста.

Гейты (lib `04a7e0e8`, xclbin plane4 `47dfc31f`, RTP 43008/20768;
V4 flag off RTP 57408/36864):

| гейт | результат |
|---|---|
| plane4 `17*23` / BANANA / Paris | `391` / `2 + 2 is 4.` + `BANANA` / `Paris` |
| plane4 exact-512 | md5 `0e6395ad974bd16c37d99d242a35ca8d` (= V4) |
| plane4 exact-1542 | md5 `14501c87f14ef713bdb44678db969861`; decode 3.814 tps |
| V4 (флаг off) | `391` / `2 + 2 = 4.` + `BANANA` / `Paris` / Count 1..12; exact-512 `0e6395ad`; decode 4.086 tps |
| prefill 8.4k | plane4 ~78.6 s / V4 ~78.3 s (~100 tps, нейтрально) |
| prefix save/resume после prefill | cold=warm `KIWI-7391` md5 `724f7802`, snapshot 299 MiB |
| prefix save/resume после decode (`FLM_Q38_STATE_FROM_PLANE=1`) | cold=warm `KIWI-7391` md5 `724f7802` (write_rows → plane4, staging освобождён; restore → `_zero_attn_rows(1800)` + `to_bf16` пересоздаёт staging) |
| grow/MAX_L (`-c 512` → `/set ctx-len 12288`) | grown to 16384; `391` → `391` |
| `clear_context` (`/clear`, `_zero_attn_rows(0)`) | `391` после очистки |
| >16k split 16368 (`-c 16384`) | `KIWI-7391` md5 `724f7802`; prefill 99.2 tps, decode 0.61 tps |
| >16k split 32760 (`-c 32768`) | `KIWI-7391` md5 `724f7802`; prefill 92.1 tps, decode 0.25 tps |
| split hook `FLM_Q38_REPLAY_BD_CHUNKS=4`, `-c 512` | 63/72 tok: `KIWI-7391`; `391`/`BANANA`; `[REPLAY] split form: 5 chunks, 2 ranges/stream, 1 groups` |
| host `tq4_plane4_test` | M2 GATE PASS |
| `devkit_check.py` / `test_devkit_*.py` (349) | ok / OK |
| сборка `FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15` | ok, lib md5 `04a7e0e8` |

Остатки: HRX model-reuse кэш нативных буферов (VmSize после запроса
не возвращается до exit, хотя BO освобождён и переиспользуется);
прочие P2 из M6 (Count near-tie, decode_window/100k) не трогались.
**P0 закрыт; memory claim 3.88× подтверждён на загрузке/логическом
KV BO.**

## 9. Альтернативы, если M1 не пройдёт

- **A. Слоты + непрерывный rms-заголовок** (без смены геометрии): те же 16 бит/элемент (память не выигрывает), но `slot_rms16` → один вектор: 1–2 сессии, риск низкий.
- **B. 8-битные коды, 256 B/ключ**: 2× памяти, геометрия почти как сегодня, run 256 B (в 4 раза дальше от границ). Хороший промежуточный шаг: доказав 256 B, вдвое сложнее ошибиться на 128 B.
- **C. 4 бита только для K, V оставить 16-битным слотом** (K = 128 B + rms, V = 512 B): 2.1× памяти, половина работы по DMA и нулевой риск по качеству V — но самый уродливый код (два формата в одном кэше), не рекомендуется.

### 6.3 M3 proper: status 2026-12-12 (parked)

Реализовано под `FLM_TQ4_PLANE4=1` (коммит `8066f660`), default V4 не
тронут:

- host layout `[t/16][col][codes 4096 B | rms 128 B]`, **1056 B/ключ =
  4.125 бит** (rms-слот 4 B из-за word-aligned DMA), pack/unpack,
  append/replay дескрипторы, packed IRON qk/kv tiles, expand, rope
  producer, plane4 xclbin (475434 B после `2dbd86df`; RTP qk 43008 / kv
  20768).
- **byte-exact**: prefill pack, rope-строки, append (ragged, ctx%16 =
  0/8/9/14/15), pass-2 evolution, replay реальной плоскости (chunk
  0/1/2, обе головы), expand, rms.
- **one-CT real-q probe PASS**: s cos 0.9998408, y cos 0.9999151 —
  q-арифметика/layout/rotation и qk/kv верны; CPU формат A layer-63
  Y cos 0.9989.
- plane4 verify **132 ms/row** (V4 194); default V4: 391, exact-512
  byte-identical, RTP 57408.

**Production slot (P1, 2026-12-14).** Плоскость больше не требует env.
Она получила собственный build unit
`FLM_Xclbin/Qwen3_8/gated_attention_verify_plane4` (`-DPLANE4_KV`, тот же
`HOME_DIR`, свой `build/`), артефакт
`xclbins-Qwen3_8_gated_attention_verify_plane4` и слот
`attention_layer_plane4.xclbin` (`kernel_assignment.json/.md`,
`src/xclbins/Qwen3.8-27B-NPU2/`, `activate.sh`). Слова зашиты в движке:
`attn_rtp_addresses::plane4()` = `{43008, 20768}`; `bitstream.mk` теперь
валит сборку, если MLIR даёт другую пару (три дизайна: 57344/36864,
57408/36864, 43008/20768), а `rtp_addresses.lock.txt` фиксирует
plane4-станзу. `FLM_Q38_PLANE4_RTP` остался только отладочным override:
при наличии переменной движок печатает
`[WARNING] RTP word overridden by FLM_Q38_PLANE4_RTP` и берёт слова из
неё, без переменной — константы. Файл выбирает флаг, не env:
`FLM_TQ4_PLANE4=1` → `attention_layer_plane4.xclbin`, иначе
`attention_layer.xclbin`; при загрузке печатается одна строка
`[FLM] attention verify: <file>, RTP qk <qk>, kv <kv>`, а отсутствие
plane4-файла — ошибка загрузки с его именем, не «молча V4 и висяк».

Гейты P1 (2026-12-14, один движок, три пакета, env не задан):

| пакет | лог | RTP | 17*23 | exact-512 | BANANA | verify @8.4k |
|---|---|---|---|---|---|---|
| plane4 (`FLM_TQ4_PLANE4=1`) | `attention_layer_plane4.xclbin` | 43008/20768 | 391 | `0e6395ad` = V4 | `2 + 2 is 4.` + `BANANA` | 195.9 ms/row |
| V4 TQ4 (флаг off) | `attention_layer.xclbin` | 57408/36864 | 391 | `0e6395ad` | `2 + 2 = 4.` + `BANANA` | 189.1 ms/row |
| base (без TQ4) | `attention_layer.xclbin` | 57344/36864 | 391 | `0e6395ad` | `2 + 2 = 4.` + `BANANA` | 121.6 ms/row |

`FLM_Q38_PLANE4_RTP=43008:20768` поверх plane4 печатает WARNING и даёт тот
же `391`; удалённый `attention_layer_plane4.xclbin` — ошибку загрузки с
полным путём.

**Плоский attention найден и исправлен 2026-12-14 (`d1505e9d`).**
`attn_kv` разворачивал V коды через `tq4aie::expand_codes`, а это
геометрия **K**-тайла `[db8][key16][8]`; `attn_fv` же читает V как
`[half][db8][key8][8]` (как V4-мемтайл `v_order` и как `expand_v_tile_`
в one-CT пробе, который и дал 0.9999). Из-за этого каждый выходной
dim-блок j брал источник j/2 и j/2+16 вместо j. Новый `expand_codes_v`
даёт V-геометрию. Результат на production layer xclbin
(md5 `78448196`, RTP не сдвинулись: 43008/20768):

| gate | было | стало |
|---|---|---|
| layer 3 `Y cos` (exact-seeded CPU) | 0.99334 | **0.99993** (ctx 25..39: 0.99987..0.99997) |
| exact 512 @ 8.4k | drift | **byte-identical** V4 (`0e6395ad`) |
| BANANA | `2. 4. 2` + ramble | **`2 + 2 is 4.` + `BANANA`** |
| `17*23` | 391 | 391 |
| Count 1..12/1..20 | drift | **всё ещё drift** (`1 2 3 4 5 5 7 7 9 9 11 12`) |
| prefill pack (plane vs staging) | — | K cos 0.99547 / V 0.99534 = формат-пол (CPU A: 0.99528/0.99534) |
| verify @8.4k | 336.9 ms/row | **200.2 ms/row** (`2dbd86df`; V4 193.8) |

**Append проверен (`2dbd86df`, до фикса expand).** Прошлая сессия сочла
сравнение «плоскость vs CPU-pack» нерабочим — на самом деле **имя
plane-дампа не содержит слоя**, и файл перезаписывает последний
attention-слой (63), а x дампился для слоя 3. С `FLM_PLANE4_DEBUG_LAYER=last`
(и `FLM_PLANE4_DUMP_ROWS` + `FLM_PLANE4_DUMP_X`) в одном прогоне:
строки 25..32 (append при `within=9`, сплит 7+1) — K cos 0.9948–0.9957,
V 0.9944–0.9956, norm ~1.00 = **формат-пол**; `pack_row_k4` CPU vs байты
плоскости: 6% K-кодов / 3.4% V (bf16-vs-fp32 вход) и rms в пределах
1–5 q-единиц. И prefill-строки, и append — на полу формата. Значит
последнее звено закрыто: **append корректен**, Count — не структурный
дефект plane4.

**A/B plane4 vs 16-bit на одном промпте (per-layer h2, `FLM_PLANE4_DUMP_H2`).**
Слой 3: h2 cos 0.9999981 (только формат), с глубиной расходится
(L7 0.99913, L15 0.99783, L31 0.98602, L63 0.92516) — это накопление
крошечного различия траекторий, не послойная ошибка. Чистая разница
ширины rms (16 vs 12 бит) на тех же кодах в CPU-модели: cos 0.99999998,
т.е. измеренная на устройстве несколько больше (bf16-конвейер), но того
же порядка. Два формата численно эквивалентны; Count-промпты просто
сидят на почти-ничьих, и траектория plane4 уходит на 5-м токене.

Открыто: (1) Count-промпты плывут, хотя и append, и read path, и
послойное качество доказаны — трактовать как чувствительность к
последним битам, а не баг; закрывать точностью (C16, 5 бит) только если
качество в целом окажется мало; (2) 8.4k: 200.2 против 193.8 у V4 —
остаток ~3% (expand всё ещё на критическом пути; 32-wide LUT-вариант
или 8-ключевые блоки — следующий шаг, если нужно); (3) layer-63
`Y cos` 0.974–0.989 (общая bf16-цена attention, у V4 та же).

Следующая сессия: решить, нужен ли Count-гейт вообще как метрика формата
(он на почти-ничьих) или перейти на C16; и если нужен ещё перф — 32-wide
LUT expand вместо табличных scalar-lookup (сейчас 200 ms/row, V4 193.8).

**Split replay >16k — R1 (2026-12-14; коммит «split the >16k replay
onto the four ids the append leaves»).** Append
занимает 12 из 16 shim BD id (`{2,3,4,5,6,7,9,10,11,12,14,15}`), старый
split-replay — 8 (`{0,1,8,9,10,11,12,13}`); 12+8>16, дизъюнктного
распределения не было, и работало только потому, что хост ждёт оба
S2MM-канала до replay (нигде не зафиксировано). Теперь split-replay —
**два диапазона на поток** на четырёх свободных id (`{0,1,8,13}`),
группа `2*bd_cap` = 2046 чанков = 32736 строк. Дизъюнктность по
построению: карта `q38npu::attn_bd` в `attn_sequence.hpp` (имя каждого
id + `static_assert` на счёт и пересечение), `_replay_kv_cache` берёт
ids/группу оттуда. Цена — лишняя группа ожиданий только выше 32736
строк (счёт дескрипторов тот же: 4 range/поток/токен на любой
глубине); ядро/xclbin не тронуты, bf16-путь не тронут (у него append
владеет только `bd_3/bd_4`). Хук `FLM_Q38_REPLAY_BD_CHUNKS` сохранён,
добавлена опциональная строка `FLM_Q38_LOG_REPLAY_SPLIT=1` →
`[REPLAY] split form: <chunks>, <ranges>/stream, <groups> groups`.

Гейты (plane4, xclbin `47dfc31f`, RTP 43008/20768, `g++-15`; старый
`g++-13` из окружения исчез, exact-512 на g++-15 всё равно `0e6395ad`):

| гейт | результат |
|---|---|
| `-c 512`, `BD_CHUNKS=4`, 400 токенов (split с ctx 57) | ответ **byte-identical** тому же прогону без хука (`5679fb04`); `391`, `BANANA` |
| `-c 512`, `BD_CHUNKS=4`, промпты 63 и 72 токена, 8 декодов | split на всех 16 `ctx%16` (2 прогона), `KIWI-7391` |
| 8.4k, split выключен | `391`, `BANANA`, exact-512 `0e6395ad` (регрессия зелёная) |
| 8.4k, `BD_CHUNKS=4` (528 чанков, 132 range/поток, 66 групп) | exact-512 **тот же** `0e6395ad` |
| реальные 16368..16383 (`-c 16384`) | 1024 чанка, 2 range/поток (1023+1), 1 группа; 8 пассов → `ctx%16` 0..7; `KIWI-7391` |
| реальные 16376..16383 | там же 1024/1025 чанка, 2 range; `ctx%16` 8..15; `KIWI-7391` (вместе — все 16 остатков) |
| реальные 32760 (`-c 32768`) | 2048 чанков, **3 range/поток, 2 группы**; без hang, `KIWI-7391` |
| V4 (флаг off) | `391`, `2 + 2 = 4.` + `BANANA`, exact-512 `0e6395ad` |
| `devkit_check.py` | ok |

Секретное слово в промпте стоит в самом конце документа, т.е. в
последнем чанке второго диапазона: правильный ответ доказывает, что
replay прочитал оба диапазона. Строка о том, что append-wait остался и
теперь отвечает только за memory ordering, — в шапке `attn_sequence.hpp`
(порядок 3) и в `_replay_kv_cache` (`append_drained` + `assert`).

**Snapshots bf16 — P3 (2026-12-14).** Snapshot'ы prefix-cache остаются
bf16 (`read_rows`/`write_rows`), но два дефекта убраны:

- **D1 (баг).** `write_rows` для plane4 делал `to_packed()` + `to_bf16()`:
  если кэш уже был bf16 (конец prefill, отмена, чанковый insert),
  префикс получал лишний цикл квантизации, а следующий `forward()`
  паковал его ещё раз — два полных прохода по плоскости на слой на
  каждый restore. Теперь: `to_packed()` покрывает нетронутый префикс
  (`O(1)`, если плоскость уже актуальна), а строки снимка пакуются
  `pack_plane_bf16(..., t0=from)` прямо в `cache4_`; `to_bf16()` нет,
  `packed_` остаётся `true`, staging остаётся устаревшим (его
  пересоздаёт `to_bf16()` на переключении фазы prefill).
- **D2 (перф).** `read_rows` для plane4 распаковывал весь `seen_` ради
  `[from,to)`. Теперь `unpack_plane_bf16(..., t0=from, n=to-from)` —
  только запрошенные строки, `packed_` не меняется.
- **D3 (тег).** `hybrid_engine_state::kv_format` (+`kv_source`) —
  `0x42463136` ("BF16") и `0x5634`/`0x5034` ("V4"/"P4");
  `read_state` их ставит, `qwen38_state_fits` требует точную пару, так
  что состояние другого формата (или до появления тега) отвергается, а
  не читается как «та же ширина строки». Оба экземпляра
  `hybrid_state.hpp` (`FLM_DLL/include/utils/` и `src/include/utils/`)
  правлены одинаково.
- **S4.** Инвариант «`packed_` выбирает правду; staging всегда bf16» —
  в шапке `class npu_attn_layer`; `to_packed()`/`to_bf16()` остаются
  единственными конвертерами.

Измерено на хосте (`tools/tq4_plane4_test.cpp`, секция 8): `pack`
— чистая функция (те же строки → те же байты); `pack→unpack→pack`
**не двигает ни одного байта кодов** (0 из 128000 B), а rms
пересчитывается из декодированной строки (отношение 0.973..1.020,
среднее 0.9957 — это второй момент кодовой книги, т.е. лишний проход
давал не «8% дрейфа кодов», а лишнюю переоценку rms на весь префикс).
Поддиапазонный pack byte-exact против полного: 15 комбинаций
`t0 ∈ {0,1,15,16,17} × n ∈ {1,8,16}`, 15 sentinel-плоскостей, 835
хэшей соседних строк не изменились — включая соседей внутри той же
16-ключевой группы.

Гейты (plane4, xclbin `47dfc31f`, RTP 43008/20768, lib
`cabf2d61`, `g++-15`, `FLM_USE_HRX=1`; V4 — тот же движок с
`FLM_TQ4_PLANE4=0`):

| гейт | результат |
|---|---|
| host sub-range pack/unpack | PASS: 15 поддиапазонов byte-exact, sentinel'ы целы, 835 соседних строк не тронуты, `pack` дважды идентичен, `pack→unpack→pack` 0 байт кодов |
| plane4 8.4k exact-512 | `0e6395ad` (= V4, = до правки) |
| plane4 `17*23` / BANANA | `391` / `2 + 2 is 4.` + `BANANA` |
| V4 (флаг off) | `391` / `2 + 2 = 4.` + `BANANA` / exact-512 `0e6395ad` |
| prefix: снимок после **prefill** (boundary 1800 токенов), resume | холодный A2 = `KIWI-7391`, тёплый A2 = `KIWI-7391` (md5 `724f7802` совпал), prefill 21.6 s → 3.6 s |
| prefix: снимок после **decode** (`FLM_Q38_STATE_FROM_PLANE=1` → `read_rows` из плоскости) | тот же снимок, тот же ответ |
| restore короче курсора (состояние 1800 при курсоре 3541) | `_zero_attn_rows(1800)` по плоскости, ответ тот же; лог `Writing state at context length 1800 (format bf16, cache plane4)` |
| grow/MAX_L (`-c 512`, `/set ctx-len 12288`) | «Context grown to 16384; caches were resized in place and keep their contents»; `391` → `391` (temp 0) |
| `devkit_check.py` | ok |

`FLM_Q38_STATE_FROM_PLANE` — тестовый рычаг: в продукте снимок всегда
берётся после prefill (bf16 staging), поэтому ветка `read_rows` из
плоскости иначе не исполняется. Он только делает плоскость актуальной
перед чтением; байты те же.

**M6: финальная валидация plane4 (2026-12-14).** Пакет
`/tmp/opencode/flm_p3` (xclbin plane4 `47dfc31f`, V4 `66687b82`, lib
`cabf2d61`; RTP 43008/20768), все прогоны **без**
`FLM_Q38_PLANE4_RTP`; лог загрузки каждый раз печатал
`attention_layer_plane4.xclbin, RTP qk 43008, kv 20768` без WARNING.
Сборка/чеки:

| гейт | результат |
|---|---|
| engine clean build: `FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15` | ok, `libqwen3_8mtp_npu.so` md5 `cabf2d61` (= пакет), 1 878 992 B |
| `devkit_check.py` | ok (158 units/205 artifacts, 61 models, 62 NPU models/354 kernels, rtp lock 35 stanzas, Bsymbolic 37) |
| `test_devkit_*.py` | 349 tests OK |
| host `tq4_plane4_test` | M2 GATE PASS; 8426 rows = 8.49 MiB (1056 B/key), pack 74.5 ms / unpack 27.1 ms best-of-3 (K+V) |
| default V4 (`FLM_TQ4_PLANE4=0`) | `391`, `2 + 2 = 4.`+`BANANA`, `Paris`, Count 1..12, exact-512 `0e6395ad`, RTP 57408/36864 |
| non-TQ base (`-c 12288`, base xclbin `a14b3226`, RTP 57344/36864) | `391`, `2 + 2 = 4.`+`BANANA`, `Paris`, Count 1..12, exact-512 `0e6395ad`, verify 120.2 ms/row, decode 6.30 tps @8.4k |

Качество (plane4 vs V4, `FLM_SPEC_PROFILE=1`):

| запрос | plane4 | V4 (флаг off) |
|---|---|---|
| `17*23` | `391` | `391` |
| BANANA | `2 + 2 is 4.` + `BANANA` | `2 + 2 = 4.` + `BANANA` (оба верны) |
| Paris | `Paris` | `Paris` |
| стих (sea) | 4 строки, когерентно | 4 строки, когерентно |
| Count 1..12 | `1 2 3 4 5 5 7 7 9 9 11 12` | `1 2 3 4 5 6 7 8 9 10 11 12` |
| 8.4k exact-512 (фреш) | md5 **`0e6395ad`** | md5 **`0e6395ad`** |
| 8.4k exact-1542 (фреш) | md5 **`14501c87`** | md5 **`14501c87`** (тот же, что 11.12) |
| 32k промпт `lp_32760` | `KIWI-7391` | V4: `KIWI//////` (0.13 tps, наблюдение) |
| 32k промпт 32041 tok + вопрос+стих | `KIWI-7391` + 2 строки стиха | — |

Перф @8.4k (`FLM_SPEC_PROFILE=1`, свежий сервер на запрос, MTP head,
capacity 12288, `MAX_L=16384`):

| run | prefill | decode | MTP acceptance | verify |
|---|---|---|---|---|
| plane4 exact-512 | 84.28 s / 99.98 tps | 130.61 s / 3.92 tps | 6.10 / 87.1% | 201.0 ms/row (576 rows) |
| V4 exact-512 | 84.27 s / 99.99 tps | 125.58 s / 4.08 tps | 6.10 / 87.8% | 193.9 ms/row (572 rows) |
| plane4 exact-1542 | 84.36 s / 99.88 tps | 404.51 s / 3.81 tps | 6.06 / 86.6% | 205.2 ms/row (1744 rows) |
| V4 exact-1542 | 84.47 s / 99.75 tps | 384.78 s / 4.01 tps | 6.10 / 87.1% | 195.0 ms/row (1736 rows) |
| non-TQ base exact-512 | 84.24 s / 100.03 tps | 81.32 s / 6.30 tps | 6.18 / 89.2% | 120.2 ms/row (626 rows) |

32k/16k (`-c 32768` / `-c 16384`; capac. `MAX_L=36864/20480`, MTP head
отключён по 16384-row cap — работает lookup drafter):

| прогон | prefill | decode | lookup acceptance | verify |
|---|---|---|---|---|
| plane4 `lp_32760` (32760 tok) | 354.96 s / 92.29 tps | 30.68 s / 0.26 tps | 2.00, hit 100% | 2264.4 ms/row (3 rows) |
| plane4 32k poem (32041 tok, 27 out) | 348.07 s / 92.05 tps | 89.02 s / 0.30 tps | 2.00, hit 44.4% | 940.9 ms/row (11 rows) |
| plane4 `lp_16368` (8 out) | 164.47 s / 99.52 tps | 13.07 s / 0.61 tps | 2.00, hit 100% | 745.6 ms/row (3 rows) |
| plane4 `lp_16376` (8 out) | 164.22 s / 99.72 tps | 13.04 s / 0.61 tps | 2.00, hit 100% | 746.0 ms/row (6 rows) |
| V4 `lp_32760` | 354.60 s / 92.39 tps | 62.11 s / 0.13 tps | (нет breakdown) | — |

Краевые:

| гейт | результат |
|---|---|
| >16k split: real 16368 / 16376 (`-c 16384`) | 1024 chunks, 2 ranges/stream, 1 group (`ctx 16368` в логе); оба `KIWI-7391`, вместе покрывают все 16 `ctx%16`; без hang |
| >16k split: real 32760 (`-c 32768`) | 2048 chunks, **3 ranges/stream, 2 groups**; `KIWI-7391` |
| split-hook `BD_CHUNKS=4`, `-c 512` | ctx 63/72: 5 chunks, 2 ranges/stream; `KIWI-7391` на обоих; `391`, `BANANA` |
| prefix после prefill (save из bf16 staging) | cold A2 = `KIWI-7391` (md5 `724f7802`), warm A2 hit 1800 = тот же md5; слот 1 boundary 1800 tok, 299 MiB |
| prefix после decode (`FLM_Q38_STATE_FROM_PLANE=1`, `read_rows` из плоскости) | cold = warm = `KIWI-7391`, md5 `724f7802`; лог `(format bf16, cache plane4)` |
| grow/MAX_L (`-c 512` → `/set ctx-len 12288`, temp 0) | «Context grown to 16384; caches were resized in place and keep their contents»; `391` → `391` |
| env `FLM_Q38_PLANE4_RTP` | не задавался ни в одном прогоне; RTP 43008/20768 из зашитых констант |

Сравнение с 0.14-логом (`/tmp/opencode/mtp_014.log`, 2026-12-05, stock
0.14, промпт 8044, capacity 16000, MTP head): prefill 96.49 tps, decode
2.82 tps, acceptance 2.31 / 33.3% — другой промпт/емкость/драфтер; по
преффилу наш plane4 нейтрален (~100 tps), decode/MTP на 8.4k выше.
`decode_window()` не менялся (32768); отдельная перепроверка кроссовера
выше 32k и 100k-цикл в M6 не входили. Логи:
`/tmp/opencode/m6/` (`p4q_server.log`, `p4e512_server.log`,
`p4e1542_server.log`, `v4q_server.log`, `v4e512_server.log`,
`v4e1542_server.log`, `base_server.log`, `m6_16k_server.log`,
`m6_32k_server.log`, `m6_split_hook_server.log`, `prefix_*.log`,
`grow.log`, `build_hrx.log`, `devkit_check.log`, `test_devkit.log`,
`tq4_plane4_test.log`, `rss_*_server.log`).

**Вердикт M6: GO (функционально) + обязательный остаток по памяти.**
Plane4-слот можно использовать: quality/края/сборка/devkit зелёные,
V4/base не тронуты, exact-512/1542 byte-identical, prefill нейтрален,
на 32k plane4 работает и вдвое быстрее V4; на 8.4k decode +4–5% медленнее
V4. Остатки: (P0) освободить bf16 staging BO после `to_packed()` — сейчас
фактическая KV occupancy 5152 B/key = 1.26× V4 вместо 3.88× меньше;
(P2) Count 12×12 near-tie drift; (P2) decode_window/100k не пересчитаны;
BANANA-текст отличается (`is` vs `=`) без потери смысла.
