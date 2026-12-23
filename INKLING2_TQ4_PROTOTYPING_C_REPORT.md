# Inkling2 TQ4 plane4 — внедрение Варианта C inline (decode) и Варианта B inline (verify)

- Ветка: `tq4-inkling2`
- База: `3d10463b` (`TQ4 Inkling2: apply system code-review fixes #1-#7`)
- Артефакты и исходники: `flm-dev-kit/FLM_Xclbin/Inkling2/{decode_layer_plane4,verify_layer_plane4}`
- Инструменты: `~/flm-toolchain/peano/llvm-aie` (Peano 22.0.0, `aie2p-none-unknown-elf`), `~/flm-toolchain/mlir-aie/install`, `xclbinutil` из `/tmp/opencode/xrt/root/usr/bin`.

## 1. Внесённые изменения

### `decode_layer_plane4` (Вариант C inline)
- `kernel/tq4_aie.h`: `CB_PAIR`/`decode16` заменены на `init_lut()` (заполнение двух 64-байтовых таблиц из `flm::tq4::CB4_BITS`), `lut_fetch32()` (`aie::lut<4, bf16>` + `aie::parallel_lookup`) и `decode64()` (32 байта кодов → 64 bf16, `load_v<32>`, `grow<64>`, `interleave_zip`, два `lut_fetch32` + `concat`).
- `kernel/glue.hpp`: `qk_p4_dec` и `attn_tail_p4_dec` переведены на `d += 64`, `v64accfloat`, `decode64()`, `::mac_elem_64` и `aie::accum<accfloat, 64>`. Указатели LUT проброшены через `attn_unit_p4_dec`; `glue_up` инициализирует таблицы при входе.
- `iron/decode_aie.py`: на glue-ядрах выделены IRON-буферы `lut_ab` (`mem_bank = 0`) и `lut_cd` (`mem_bank = 3`) и переданы в `glue_up`/`glue_dn`.

### `verify_layer_plane4` (Вариант B inline)
- `kernel/tq4_aie.h`: `CB_PAIR`/`decode16` заменены на `init_lut()` и `decode32()` (`aie::lut<4, bf16>` / `aie::parallel_lookup`).
- `kernel/attn_scores.hpp`: `qk_dot_p4`, `score_unit`, `score_self_unit` используют `decode32()` и принимают указатели LUT.
- `kernel/decode_core.cc` (`decode_core`/`decode_core_hn`): при входе вызывается `init_lut`, указатели проброшены в `score_unit`/`score_self_unit`.
- `kernel/glue.hpp`: `decode_v_p4` использует `decode32()`, указатели LUT проброшены из `glue_up`.
- `iron/verify_aie.py`: `lut_ab` (`mem_bank = 0`) и `lut_cd` (`mem_bank = 3`) выделены на glue-ядрах и stream-ядрах и переданы в ядра.

## 2. Размещение LUT по банкам

- В IRON обоим буферам выставлены `mem_bank = 0` и `mem_bank = 3` (как в `Qwen3_8`), плюс явные 64-байтово-выровненные адреса, поскольку в `Inkling2` включён `--alloc-scheme=basic-sequential`, а `bank-aware` не может разложить буферы больше банка (16 КБ) вроде `ga` = 40 КБ.
- `basic-sequential` сортирует буферы по размеру и игнорирует `mem_bank`, поэтому адреса заданы явно:
  - `lut_ab`: сразу после стека ядра (начало банка 0);
  - `lut_cd`: по смещению `0xFBC0` (банк 3, с хвостом 1 КБ под `.data`/`.rodata`).
- Проверка по собранным ELF (собственная память каждого тайла, база `0x70000`, банк = 16 КБ):
  - `decode_layer_plane4`: 15 тайлов с LUT, везде `lut_ab` в банке 0, `lut_cd` в банке 3;
  - `verify_layer_plane4`: 31 тайл с LUT, везде `lut_ab` в банке 0, `lut_cd` в банке 3.
- RTP-адреса не затронуты: plane4 decode/verify не генерируют `rtp_addresses.txt`, `prefill_attention` не менялся, `rtp_addresses.lock.txt` и заголовки движка (`inkling2_npu_attn.hpp`, `seq_gen.hpp`) не изменялись.

## 3. Сборка и статические гейты

Собраны через:
- `Inkling2/decode_switches_plane4/build.sh build` → `decode_plane4.xclbin`, `inkling2_decode_plane4.switches`;
- `Inkling2/verify_switches_plane4/build.sh build` → `verify_plane4.xclbin`, `inkling2_verify_plane4.switches`;
- `make bitstream` в обоих юнитах → `check_routes: OK (9 packet flows, 32 circuit flows)` для decode и verify.

Результаты гейтов:
- `inkling2_plane4_elf_gate.py`: **PASS**, 64 ELF, max `.text` **16 304 B** (≤ 16 384), max local **64 644 B** (≤ 65 536), `SIGN_SCALE % 64 == 0` во всех ELF.
- `inkling2_plane4_m2_gate.sh`: **`M2 GATE: PASS (plane4 decode + verify, 0 skipped step(s))`**.
- `devkit_check.py`: **`devkit_check: ok`**.

Артефакты скопированы в `src/xclbins/Inkling-2-Mini-NPU2/` и `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/` (MD5 совпадают):

| Артефакт | Размер | MD5 |
|---|---:|---|
| `decode_plane4.xclbin` | 541 098 B | `d524a7b2eea6bfde7f59a0d712ae8880` |
| `inkling2_decode_plane4.switches` | 839 434 B | `a54b01a34d97814375ecfeedf6d4adeb` |
| `verify_plane4.xclbin` | 529 933 B | `506db2e3f8b4a1caa739331fd91bd5f5` |
| `inkling2_verify_plane4.switches` | 620 322 B | `220f200f1bbbca9caa49583c8b047a70` |

## 4. Живые NPU2-гейты

Условия: `~/0.17-tq4/flm serve inkling-2-dflash2:mini -c 65536 --pmode performance`, `FLM_TQ4=1 FLM_TQ4_PLANE4=1`, один NPU-инстанс, процесс после каждого прогона завершался `CLEAN`. Ошибок `[hrx][ERROR]`, `DEADLINE`, `DID NOT COMPLETE`, `verify/decode continues on the host`, `WARNING` в логах нет (0). `dmesg` недоступен в контейнере (`Operation not permitted`), `journalctl -k` пуст.

### 4.1. Точность (`temperature=0`, `FLM_DFLASH=0`)

| Проверка | `prompt_tokens` | `completion_tokens` | Результат | Ответ |
|---|---:|---:|---|---|
| `17*23` | 26 | 47 | PASS | `391` |
| `Paris` | 20 | 42 | PASS | `Paris.` |
| `is_prime` | 25 | 399 | PASS | полный валидный Python-код (`def is_prime`, `math.isqrt`) |
| needle `KIWI-7391` (~25k) | 25 232 | 194 | PASS | `KIWI-7391` (точно, `max_tokens=512`) |

Примечание: при `max_tokens=128` модель на needle исчерпала лимит в `reasoning_content` до финального ответа; с `max_tokens=512` финальный `content` равен `KIWI-7391`.

### 4.2. Скорость (`FLM_DFLASH=0`, `max_tokens=128`, `INKLING2_DECODE_TIME=1`)

Медианы по устойчивой части шагов `[INKLING2_DECODE_TIME]` (без первого/последнего шага):

| Контекст | `prompt_tokens` | `decoding_speed_tps` | `total` median | `run` median | `wait` median |
|---|---:|---:|---:|---:|---:|
| short (`kv < 100`) | 26 | **12.22** | 82.6 ms | 73.5 ms | 64.7 ms |
| long | 25 227 | **6.35** | 157.3 ms | 148.1 ms | 138.6 ms |
| long | 30 003 | **5.90** | 168.8 ms | 159.7 ms | 150.3 ms |

Сравнение с исходным `~265 мс/токен` / `3.77 tok/s` до оптимизации:
- на `~25.2k`: `total` 265 → 157.3 мс (**1.69×**), `wait` 245 → 138.6 мс (**1.77×**), скорость 3.77 → 6.35 tok/s (**1.68×**);
- на `~30.0k`: `total` 265 → 168.8 мс (**1.57×**), `wait` 245 → 150.3 мс (**1.63×**), скорость 3.77 → 5.90 tok/s (**1.56×**);
- на short: `total` 82.6 мс, `wait` 64.7 мс, скорость 12.22 tok/s.

### 4.3. DFlash2 (`FLM_DFLASH=1`)

Короткий greedy (`temperature=0`, `max_tokens=220`):
- `17*23` → `391`, `completion_tokens=59`, `decoding_speed_tps` **19.25–19.43** (два прогона), AL **5.56 / 5.04**, hit rate **79.4% / 71.9%**; `total` median ~94.5 мс, `wait` ~67.5 мс.
- `Paris` → `The capital of France is Paris.`, `completion_tokens=52`, `decoding_speed_tps` **14.78**, AL **4.79**, hit rate **68.4%**.
- Значения ниже ранее наблюдавшихся ~20.6/16.8 tok/s примерно на 6–12% при одновременном снижении prefill short tok/s (22–25 против ~28–30), что указывает на нагрузку/частоту CPU хоста; NPU-составляющая `wait` осталась на уровне ~67 мс.

Средний контекст `prompt_tokens=8907`, `max_tokens=128`, `temperature=0`:
- `acceptance length`: **4.38**, hit rate **62.5%**, `guard_skips=107`;
- `decoding_speed_tps`: **8.22** (`decoding_duration` 15.575 с, prefill 33.664 с / 264.6 tok/s);
- `total` median 117.3 мс, `run` 108.1 мс, `wait` 98.6 мс.

Итог: гейты точности, скорости и DFlash2 на NPU2 пройдены (с оговоркой по абсолютной скорости короткого DFlash2 ~19.4 tok/s на текущем хосте).

## 5. Коммит

Изменения исходников, обновлённые `.xclbin`/`.switches` в `src/xclbins/Inkling-2-Mini-NPU2/` и этот отчёт закоммичены в ветку `tq4-inkling2`.
