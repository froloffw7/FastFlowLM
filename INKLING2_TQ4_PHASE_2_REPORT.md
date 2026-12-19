# Inkling2 TQ4 plane4 — Phase 2 report (`tq4-inkling2`)

Ветка: `tq4-inkling2`. Цель Phase 2: изолированные AIE/IRON юниты
`decode_layer_plane4`, `verify_layer_plane4`, `decode_switches_plane4`,
`verify_switches_plane4`, зелёный автономный M2-гейт и артефакты `.xclbin` /
`.switches` без изменения базовых файлов в `src/xclbins/`.

## 1. Среда сборки

Использованы:
- XRT `xclbinutil`: `/tmp/opencode/xrt/root/usr/bin/xclbinutil` (добавлен в `PATH`);
- `MLIR_AIE_DIR=$HOME/flm-toolchain/mlir-aie`;
- `PEANO_INSTALL_DIR=$HOME/flm-toolchain/peano/llvm-aie` (Peano clang 22.0.0, aie2p);
- `source flm-dev-kit/FLM_Xclbin/setup.sh`.

## 2. Новые юниты

### 2.1 `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/`

Скопирован из `decode_layer/`, базовая директория не изменялась. `Makefile`
собирает ядра с `KERNEL_ARGS := -DPLANE4_KV`; `makefiles/kernel.mk` добавляет
`-I <repo>/FLM_Xclbin/common/kernel` и отслеживает общие заголовки.
`iron/decode_aie.py` импортирует `TQGeometry` из `common/iron/tq4.py`, строит
`TQGeometry(head_dim=128, kv_heads=8, rotary_dim=0)` и проверяет:
`num_cols=4`, `chunk_bytes=2176`, `group_bytes=8704`, `key_bytes=544`,
`layer_key_bytes=1088`, `rope_code_off=0`, `rope_pass_bytes=4352`.
`GLUE_A=10240` (float) для plane4 scratch, стек/остальные буферы прежние.

Новый адаптер `kernel/tq4_aie.h`: `geometry<128,16,8,8,4,0>`,
`rope_geometry<128,0,16>`, `CB4/CB4_BITS` (сверены с общим заголовком),
`decode8`, `domain128`/`wht128`, таблица знаков `SIGN_SCALE[128]`,
`pack_row_p4`, предвычисленные ключи/середины `CB4_KEY`/`CB4_MID_KEY` для
`nearest_code_p4`, смещения column-major чанка (`p4_code_off`/`p4_rms_off`).
`kernel/flm_rsqrt.h` скопирован из `Inkling2/lm_head/kernel/`.

В `kernel/glue.hpp` под `#if defined(PLANE4_KV)` реализован полный цикл:
- `conv_head` (fp32/bf16 до квантования) → K l2-clip / V rms-norm → bf16 →
  `pack_row_p4` → запись в column-major plane4 чанки (2176 B на колонку:
  codes `[16 keys][2 heads][64 B]` + rms `[2 heads][16 keys][4 B]`, ключ
  `slot*128 + hi*64`, rms `2048 + hi*64 + slot*4`; `hi = g & 1`);
- Q: clip/tau/log2e/1/sqrt(128) → полный forward WHT (`domain128`) →
  bf16 `hi+lo` в `A_BQ`;
- self-attention по деквантованным значениям собственного упакованного чанка
  `[P4_K 2176 B][P4_V 2176 B]` (QK по полному `hi+lo` Q с rms ключа, softmax,
  P*V с rms значения);
- кэш: 4736-B carrier на 16 ключей `[K 2176][V 2176][384 pad]`, две 8-ключевые
  половины (`t0=0/8`), `gather_tv` + online softmax/rescale + register-decoder QK/PV;
- O: деление на `l`, `from_domain128` (inverse WHT/signs) до `sigmoid(gate)`,
  bf16-выход 6 y-units; в `A_OUT+256` пишется компактный дескриптор строки
  `[K codes 64 B][K rms 4 B][V codes 64 B][V rms 4 B]`.
- `OP_RMS` и старый bf16 attention путь под `PLANE4_KV` исключены из
  компиляции (fused engine использует `OP_ATTN`/`OP_MIX`/`OP_CTOUT`).

### 2.2 `flm-dev-kit/FLM_Xclbin/Inkling2/verify_layer_plane4/`

Создан из прототипа `/tmp/opencode/verify_layer_plane4/`, но с полным циклом
plane4 и **полным `hi+lo` Q** для точного bf16-скоринга. `Makefile`:
`KERNEL_ARGS := -DPLANE4_KV`; `iron/verify_aie.py` проверяет `TQGeometry(128, 8,
rotary_dim=0)` и параметры чанка (как в decode). `glue.hpp`: `VERIFY_CAPS = 7`
(биты 0/1 существующих caps + bit 2 `PLANE4 = 4`).

Пайплайн:
- `conv_head` + clip/norm + `pack_row_p4` четырёх строк в column-major чанки
  (K-чанк в `b + S_SELF`, V-чанк в `a + P4_V`, `hi = g & 1`); `to_bf16` вне
  записи старых record-буферов не используется;
- Q setup: clip/tau/log2e → `domain128` → bf16 `hi+lo` `b + S_QB` (layout
  `[NR][3][hi128|lo128]`); r/rel_bias остаются в исходном домене;
- partner stream core (`decode_core.cc`, `attn_scores.hpp`) считает QK по
  полному `hi+lo` Q (`qk_dot_p4`), масштабирует rms ключа, добавляет rel_bias и
  NEG-маску; под `PLANE4_KV` партнёр также считает self-pass строки
  (`score_self_unit`, K-чанк в `b+S_SELF`) в общий mailbox;
- glue_up: softmax/rescale/P*V по деквантованным V-кодам с rms; 16-ключевой
  carrier обрабатывается как две 8-ключевые половины (W_CONS один раз на
  carrier, M_FREE/M_FULL на половину);
- O: `from_domain128` до `sigmoid(gate)`, bf16; выход 31 y-unit: conv ring
  1024 float (11), полный 2176-B K-чанк (6), полный V-чанк (6), O 768 float (8).

### 2.3 Решение лимита 16 KiB `.text`

Применены приёмы сжатия Peano/AIE2P:
- единая `__attribute__((noinline, minsize))` 128-мерная WHT (`wht128`) и
  `domain128` (один экземпляр на объект; знаки + `1/sqrt(128)` свёрнуты в
  rodata таблицу `SIGN_SCALE`, без дублирования WHT по головам Q/O/K/V);
- `#pragma clang loop unroll(disable)` на внешних циклах attention/PV/domain и
  на стадиях WHT;
- нативная `aie::exp2<bf16>` (`vexp2`) вместо полинома `exp2_p/exp2_v`;
- низко-точные векторные `fmul`/`fma` для conv/dot/rsqrt без fp32-libcalls
  (в ELF не осталось libcall-тел вроде `__mulsf3/__divsf3`);
- предвычисленные integer-ключи и середины кодовой книги для nearest-code;
- `PLANE4_KV` полностью исключает старый bf16 attention-код из обоих glue-ядер;
- в verify QK/self-скоринг вынесен в partner core, из glue_up удалены
  дублирующие QK/rows_dot/self-bias функции; в decode объединены softmax+PV
  хелперы и убран неиспользуемый `OP_RMS` в plane4-варианте.

## 3. Сборки и маршруты

- `Inkling2/decode_layer_plane4`: `make bitstream -j8` — **OK**
  (`build/xclbins/decode.xclbin`, 538 426 B);
  `check_routes.py` — **`check_routes: OK (9 packet flows, 32 circuit flows)`**.
- `Inkling2/verify_layer_plane4`: `make bitstream -j8` — **OK**
  (`build/xclbins/verify.xclbin`, 525 146 B);
  `check_routes.py` — **`check_routes: OK (9 packet flows, 32 circuit flows)`**.
- Оба unit'а проходят CDO-упаковку aie-rt без переполнения program memory.

### 3.1 Program memory (ELF `.text`, лимит 16 384 B)

| Unit | Kernel (cores) | `.text`, B | Свободно до 16 384 B |
|---|---|---:|---:|
| `decode_layer_plane4` | `glue_up.o` (8, row 2) | **15 984** | 400 |
| | `decode_core.o` (16, rows 3–4) | **16 016 / 16 064** | 368 / 320 |
| | `glue_dn.o` (7, row 5 cols 1–7) | **14 640** | 1 744 |
| | `hub.o` (1, tile 0,5) | **12 368** | 4 016 |
| `verify_layer_plane4` | `glue_up.o` (8, row 2) | **15 728** | 656 |
| | `decode_core.o` (15, rows 3–4) | **15 888** | 496 |
| | `decode_core_hn.o` (1, tile 0,4) | **13 200** | 3 184 |
| | `glue_dn.o` (7, row 5 cols 1–7) | **13 216** | 3 168 |
| | `hub.o` (1, tile 0,5) | **15 632** | 752 |

Все 64 ELF-ядра обоих юнитов: `.text <= 16384 B` (максимум 16 064 B).
Размеры kernel-object'ов: decode — `decode_core.o 15 208`, `glue_dn.o 13 984`,
`glue_up.o 15 952`, `hub.o 8 604`; verify — `decode_core.o 18 064`,
`decode_core_hn.o 15 604`, `glue_dn.o 15 536`, `glue_up.o 15 888`,
`hub.o 11 868` B (в `.o` есть секции, отбрасываемые линкером/GC).

### 3.2 Local memory (лимит 65 536 B на tile)

Формула: `stack + локальные IRON buffers + .data/.rodata + .bss` в окне
локальной памяти ядра (ld.script + ELF section headers). Гейт считает буферы
ниже окна shared-памятью соседнего tile.

| Unit | Kernel | stack, B | IRON bufs, B | `.data/.bss`, B | Занято, B | Свободно, B |
|---|---|---:|---:|---:|---:|---:|
| `decode_layer_plane4` | `glue_up.o` (8) | 8 192 | 53 248 | 672 | **62 112** | 3 424 |
| | `decode_core.o` (16) | 8 192 | 41 872 / 44 432 | 24 | **50 088 / 52 648** | 12 888 |
| | `glue_dn.o` (7) | 8 192 | 49 536 | 0 | **57 728** | 7 808 |
| | `hub.o` (1) | 4 096 | 4 736 | 92 | **8 924** | 56 612 |
| `verify_layer_plane4` | `glue_up.o` (8) | 5 120 | 52 560 | 672 | **58 352** | 7 184 |
| | `decode_core.o` (15) | 5 120 | 59 840 | 64 | **65 024** | 512 |
| | `decode_core_hn.o` (1) | 5 120 | 59 840 | 36 | **64 996** | 540 |
| | `glue_dn.o` (7) | 5 120 | 49 536 | 0 | **54 656** | 10 880 |
| | `hub.o` (1) | 4 096 | 7 872 | 92 | **12 060** | 53 476 |

Максимум local memory: **65 024 B** (verify `decode_core.o`, 512 B свободно) ≤
65 536 B. `SIGN_SCALE` (512 B) в `.data` glue_up учтён в таблице.

## 4. Switches, caps, build_units

### 4.1 `decode_switches_plane4/` и `verify_switches_plane4/`

Созданы изолированные unit'ы с собственными `build/work` (не используют
`decode_switches/build`), общий `../switches/switch_files.cpp` только читают.
`decode_switches_plane4/build.sh` собирает `decode_layer_plane4` + `lm_head`;
`verify_switches_plane4/build.sh` — `verify_layer_plane4` + `lm_head8` и сам
штампует `USER:I2V8_CAPS` значением `VERIFY_CAPS` из glue.hpp (ожидается 7 =
bits 0/1 + bit 2 `PLANE4=4`).

Сгенерированные артефакты (собственные build-деревья unit'ов):

| Артефакт | Размер, B | SHA-256 |
|---|---:|---|
| `decode_switches_plane4/build/xclbins/decode_plane4.xclbin` | 538 426 | `1021bd97…b57941` |
| `decode_switches_plane4/build/xclbins/inkling2_decode_plane4.switches` | 672 334 | `f1e7267b…b31cb61` |
| `verify_switches_plane4/build/xclbins/verify_plane4.xclbin` | 525 389 | `19805e45…a873a6` |
| `verify_switches_plane4/build/xclbins/inkling2_verify_plane4.switches` | 618 770 | `ed1e2465…fc4e7c6` |

Проверки switches: формат `INK2SW1`; `cold_dec`, `dec_then_lmh`, `lmh_then_dec`
с `packet_arg=4`; `verify_plane4.xclbin` читается `inkling2_caps::parse` как
**caps 7** (bit 2 установлен), базовый `src/xclbins/Inkling-2-Mini-NPU2/verify.xclbin`
— **caps 3** (bit 2 отсутствует, fail-closed сохранён).

### 4.2 Реестр и caps

- `flm-dev-kit/FLM_Xclbin/build_units.json`: добавлены 4 записи
  `Inkling2/decode_layer_plane4`, `Inkling2/verify_layer_plane4`,
  `Inkling2/decode_switches_plane4`, `Inkling2/verify_switches_plane4`
  (`model_types: []`, новые artifact-имена); старые записи не менялись.
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_caps.hpp`: добавлены
  `PLANE4 = 4` и `has_plane4()`; парсинг axlf не менялся.
- `kernel_assignment.*` / `rtp_addresses.lock.txt` не менялись (Phase 2
  opt-in units, `src/xclbins` не тронут).

## 5. Автономный M2-гейт (CPU, без NPU/XRT)

Запуск: `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_m2_gate.sh`
(все шаги: C++ M2-тесты, `check_routes.py` обоих unit'ов, ELF `.text`/local
memory гейт, `inkling2_caps_test`). Итог: **`M2 GATE: PASS (plane4 decode +
verify, 0 skipped step(s))`**. Пороги тестов явно зафиксированы: `Cosine >= 0.99`,
`Rel-L2 < 0.15`.

### 5.1 `decode_layer_plane4` M2 (`inkling2_decode_layer_plane4_m2_test.cpp`)

| Case | N | T | ring | win | Cosine | SNR, dB | Rel-L2 | MaxAbs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `global_conv` | 512 | 4 | 0 | 0 | 0.993447 | 18.83 | 0.11438 | 0.01452 |
| `swa_ring1024` | 2304 | 4 | 1024 | 1024 | 0.994458 | 19.56 | 0.10514 | 0.01195 |
| `swa_ring2048` | 2304 | 4 | 2048 | 1024 | 0.995016 | 20.02 | 0.09975 | 0.01203 |
| `partial_group_1003` | 1003 | 4 | 0 | 0 | 0.993932 | 19.17 | 0.11000 | 0.01200 |
| `partial_group_17` | 17 | 1 | 0 | 0 | 0.994412 | 19.53 | 0.10557 | 0.07140 |
| `short_decode_T1` | 64 | 1 | 0 | 1024 | 0.993936 | 19.18 | 0.10996 | 0.04385 |
| `rel_bias_beyond_1024` | 1200 | 1 | 0 | 0 | 0.994607 | 19.68 | 0.10376 | 0.00922 |

Дополнительно: layout offset contract (`plane4_layout` column-major == 2176-B
chunk, 4 columns, 8704 group, 544/1088 B/key) PASS; GQA 24 Q-голов → 8 KV-голов
(3:1), одинаковые входы в группе дают идентичные выходы — PASS.

### 5.2 `verify_layer_plane4` M2 (`inkling2_verify_layer_plane4_m2_test.cpp`)

8-строчный verify-батч моделируется как две 4-строчные задачи с split
`hr=1..4` (QK строк <hr от glue, остальные от partner; под PLANE4 партнёр
считает все строки — результат тот же), общим softmax/PV и проверкой
rollback.

| Case | hr | N | T | slot | Cosine | SNR, dB | Rel-L2 | MaxAbs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `verify_global_conv` | 2 | 512 | 8 | 8 | 0.994874 | 19.90 | 0.10113 | 0.01695 |
| `verify_swa_ring2048` | 2 | 2300 | 8 | 4 | 0.993837 | 19.10 | 0.11087 | 0.01279 |
| `verify_swa_ring1024` | 2 | 2300 | 8 | 4 | 0.994336 | 19.46 | 0.10640 | 0.01222 |
| `verify_partial_group` | 2 | 1003 | 8 | 3 | 0.994067 | 19.27 | 0.10882 | 0.01401 |
| `verify_slot0_0` | 1 | 264 | 8 | 0 | 0.993984 | 19.21 | 0.10954 | 0.02670 |
| `verify_slot0_8` | 1 | 272 | 8 | 8 | 0.993816 | 19.09 | 0.11109 | 0.02710 |
| `verify_slot0_12` | 1 | 276 | 8 | 12 | 0.994004 | 19.22 | 0.10935 | 0.02154 |
| `verify_rel_beyond` | 2 | 1200 | 8 | 8 | 0.994727 | 19.77 | 0.10265 | 0.01199 |
| `verify_hr_split` (hr=1..4, 4 прогона) | 1..4 | 512 | 8 | 8 | 0.993901 | 19.15 | 0.11030 | 0.01615 |

Rollback snapshot/reject/partial commit: `ring=64, P=64/60, keep=0,1,4,8` — все
8 проверок PASS (принятые строки/state сохранены, отклонённые SWA-слоты/ring
восстановлены, 16-ключевые packed-чанки не повреждены). Caps:
`PLANE4=4`, `parse(7)=7` с bit2, `parse(3)=3` без bit2, unstamped=0 — PASS.

### 5.3 `check_routes.py` и прочие гейты

- `check_routes decode_layer_plane4/decode`: `OK (9 packet flows, 32 circuit flows)`.
- `check_routes verify_layer_plane4/verify`: `OK (9 packet flows, 32 circuit flows)`.
- ELF gate: 64 ELF, максимальный `.text` 16 064 B, максимальный local memory
  65 024 B — PASS.
- `python3 .github/script/ci/devkit_check.py` — **`devkit_check: ok`**
  (215 build units, 272 artifacts).
- Базовые артефакты в `src/xclbins/Inkling-2-Mini-NPU2/` не изменялись:
  md5 `decode.xclbin=557fbaf2…`, `verify.xclbin=4cd20359…`,
  `inkling2_decode.switches=c5fdcf42…`, `inkling2_verify.switches=e43ca265…`;
  базовый `verify.xclbin` по-прежнему caps 3; `devkit_check.py` зелёный.
- `host/host.cpp` в новых юнитах — копия базового хоста (не входит в
  M2-гейт и не переписывался под новый plane4 output-формат; это работа
  Phase 3 engine/host интеграции).

## 6. Изменённые/добавленные файлы

- `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/` (Makefile, makefiles,
  iron, kernel, host, check_routes.py);
- `flm-dev-kit/FLM_Xclbin/Inkling2/verify_layer_plane4/` (то же);
- `flm-dev-kit/FLM_Xclbin/Inkling2/decode_switches_plane4/{Makefile,build.sh}`;
- `flm-dev-kit/FLM_Xclbin/Inkling2/verify_switches_plane4/{Makefile,build.sh}`;
- `flm-dev-kit/FLM_Xclbin/build_units.json` (4 новые записи);
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_caps.hpp` (`PLANE4=4`,
  `has_plane4`);
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_decode_layer_plane4_m2_test.cpp`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_verify_layer_plane4_m2_test.cpp`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_elf_gate.py`;
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_m2_gate.sh`;
- этот отчёт.
