# Inkling2 TQ4 — отчёт: standalone `lm_head.xclbin` на HRX и ускорение `decode_layer_plane4`

Ветка: `tq4-inkling2`.

## 1. Итог

- Собран `lm_head.xclbin` из существующего юнита `FLM_Xclbin/Inkling2/lm_head` и подключён на HRX
  как отдельный `npu_app`/hw_context (без `.switches`, ELF и `aiebu`). Пропускная способность и
  корректность подтверждены HRX-пробой; в движке `lm_head` на NPU включается лениво при наличии
  файла, при отсутствии/ошибке загрузки или падении run'а автоматически используется host `lm_head`.
- В `decode_layer_plane4` горячие циклы `qk_p4_dec` и `attn_tail_p4_dec` переведены на 32-мерные
  чанки (по два `decode16` на шаг), а в `attn_tail_p4_dec` rms и масштабированные вероятности
  считаются один раз на ключ вне цикла по размерности. Оба изменения укладываются в прежний
  ELF-бюджет: `.text 16384 B <= 16384`, `local 63104 B <= 65536`.
- На `prompt_tokens = 8907` decode ускорен с **5.18 до 6.01 tok/s (+15.9%)**;
  `run.wait()` снижен с **172.46 до 148.48 мс/токен (-13.9%)**, `lm_head` — с **11.21 до 8.77 мс**
  (с учётом переключения контекста), итог на токен — с **193.66 до 166.93 мс (-13.8%)**.
  На коротком контексте: **11.72 tok/s** (`Paris`), `17*23 -> 391` — **11.43 tok/s**.

## 2. Артефакты

| Артефакт | Размер | MD5 | Где лежит |
|---|---:|---|---|
| `lm_head.xclbin` | 102 602 B | `ab604a85c67c62efda6cabeb913c0eb8` | `src/xclbins/Inkling-2-Mini-NPU2/`, `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/` |
| `decode_plane4.xclbin` | 549 562 B | `0999cfb2fae3cc296a022847062c51d8` | `src/xclbins/Inkling-2-Mini-NPU2/`, `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/` |
| `inkling2_decode_plane4.switches` | 685 830 B | `c10a86815ce5558f10edb2953a552496` | `src/xclbins/Inkling-2-Mini-NPU2/`, `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/` |
| `libinkling2_npu.so` | 1 990 248 B | `1120da69d553206b7a6c18ecdf233746` | `flm-dev-kit/FLM_DLL/build/lib/`, `~/0.17-tq4/lib/` |

`decode_plane4.xclbin` и `inkling2_decode_plane4.switches` пересобраны через
`Inkling2/decode_switches_plane4` (`make bitstream`), поэтому XRT-совместимые switches теперь
согласованы с новым plane4-ядром и `lm_head.xclbin`; HRX-путь switches не использует.
`lm_head.xclbin` собран как `cd Inkling2/lm_head && make bitstream MODEL_TYPE=INKLING2`.
`src/xclbins` и `~/0.17-tq4/xclbins` совпадают по MD5.

## 3. Standalone `lm_head.xclbin` на HRX

### 3.1 Юнит и сборка

- Вопреки формулировке исходного задания, `FLM_Xclbin/Inkling2/lm_head/` не содержит `host/host.cpp`
  (он есть только у 8-строчного `lm_head8`); юнит состоит из `iron/lm_head_aie.py`,
  `iron/q4k_mm.py`, `kernel/qmm.cc` и makefiles. `build_units.json` уже содержал
  `Inkling2/lm_head -> xclbins-Inkling2_lm_head`.
- Топология — 8 колонок x 4 core-ряда (полный массив NPU2), поэтому `lm_head` и
  `decode_layer_plane4` не могут делить один hw_context; отдельный `npu_app` — штатная схема
  (как у Qwen3.5 на HRX).
- Ядро `qmm` для `MODEL_TYPE=INKLING2` использует `VOCAB_SIZE=201024`, `MODEL_DIM=2304`,
  `LM_HEAD_NORM=0` (x приходит после final-norm); RTP-патчей в kernel нет, `rtp_addresses.lock.txt`
  не менялся. ELF-проверка собранного `lm_head`: 32 ELF, max `.text 1360 B`, max local `34946 B`.
- Слоты: у `inkling-2:mini` было 14 слотов, с `lm_head.xclbin` стало 15 (лимит
  `npu_xclbin_manager::max_xclbins = 16`). В `kernel_assignment.json` и `kernel_assignment.md`
  добавлен слот `lm_head.xclbin -> xclbins-Inkling2_lm_head`.

### 3.2 Интеграция в движок

- `inkling2_lm_head` теперь компилируется и для HRX: `run_` имеет тип `flm_rt::run`, в `run()`
  добавлены `hrx::stream_mu()` на всё окно (flush x -> dispatch -> wait -> sync y) и HRX-ветка
  `run_.wait()`; `guest_run()` и guest-конструктор оставлены только для XRT.
- В `inkling2_npu_detail.hpp` добавлен `std::unique_ptr<inkling2_lm_head> lmh` (HRX-only).
  В `Impl::make_fused()` он создаётся лениво один раз при существующем `lm_head.xclbin`; отсутствие
  файла, `INKLING2_NPU_LMH=0`, исключение конструктора или `false` от `run()` оставляют/переключают
  `lm_head` на host с явной строкой в логе. В `Impl::decode_npu()` после успешного decode-замета
  вызывается `lmh->run(x_out(), logits_f32)`, при отказе — существующий host-путь.
- Лог при штатной работе:
  `[inkling2]  lm_head on the NPU (.../lm_head.xclbin)`.
- `inkling2_lm_head_probe.cpp` адаптирован для HRX (`hrx::device`), собран как `i2lmprobe`.

### 3.3 HRX-проба `lm_head`

`./i2lmprobe ~/models/models/Inkling-2-Mini-NPU2/model.q4nx <lm_head.xclbin> 4`:

- setup 206 мс; `argmax` host/NPU **4/4**; top-8 common **31/32**; worst relative rms **3.34e-3**;
  worst `|diff|` 0.031; padding rows 0.
- host `lm_head` **10.26 мс**; NPU `lm_head`: первые 4 прогона 7.89 мс (включая первый H2D
  flush весов), steady-state 50 прогонов — **5.683 мс** устройство + **0.166 мс** soft cap =
  **5.85 мс/токен**.
- В движке поле `lm=` включает также переключение hw_context (decode -> lm_head -> decode),
  поэтому steady `lm=` составляет **~8.4–8.8 мс** против **11.2 мс** у host `lm_head`.

## 4. Оптимизации `decode_layer_plane4`

Файл `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/kernel/glue.hpp`:

1. `qk_p4_dec`: чанк ключа увеличен с 16 до 32 измерений: на шаг `d` два вызова `decode16`
   объединяются через `aie::concat`, rms декодируется один раз на ключ и broadcast'ится в
   `vector<bf16,32>`; три `accfloat`-аккумулятора по 32 lane обслуживают 3 головы (hi+lo части q).
   Число шагов цикла по `d` сокращено с 8 до 4, операций `aie::mac` — вдвое.
2. `attn_tail_p4_dec`: вынесен отдельный цикл по ключам, где один раз на ключ вычисляется `rv`
   (rms -> bf16) и произведение `pp[4*t+c] * rv` для трёх голов в `ps[32]`. Внутри цикла по
   размерности остались только `decode16` (два на 32 измерения), broadcast `p0/p1/p2` и три
   `aie::mac` по 32 lane; убраны повторные `vconv`/`vbcst`/`vmul`/`concat` и снижено давление на
   регистры.

Проверены и отклонены по лимиту ELF: 64-ширинный `qk_p4_dec`/`attn_tail_p4_dec` (`.text` до
17 648 B при попытке убрать rms-mul и до 16 560 B у tail64), а также вынесенный `decode64`.
Вариант 32-wide qk + 32-wide tail укладывается ровно в лимит и оказался самым быстрым из
укладывающихся.

Гейты ядра:

- `inkling2_plane4_elf_gate.py Inkling2/decode_layer_plane4`:
  **PASS**, 32 ELF, `max .text 16384 B (<= 16384)`, `max local 63104 B (<= 65536)`.
- `check_routes`: `OK (9 packet flows, 32 circuit flows)`.
- `bash flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_plane4_m2_gate.sh`:
  **M2 GATE: PASS (plane4 decode + verify, 0 skipped step(s))**.

## 5. Замеры

Все замеры: `~/0.17-tq4/flm serve inkling-2:mini -c 65536`, `FLM_TQ4=1 FLM_TQ4_PLANE4=1`,
`OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`, `INKLING2_DECODE_TIME=1`, `--max-tokens 128`
(для длинного — `--reps 740`, `prompt_tokens=8907`), один процесс на NPU.

### 5.1 Длинный контекст (`prompt_tokens = 8907`)

| Метрика | Baseline (`p5_audit_ctrl_after_740`, коммит `d7904a2a`) | Финал (`p5_audit_final_long_installed`) | Изменение |
|---|---:|---:|---:|
| `decoding_speed_tps` | 5.1849 | **6.0104** | **+15.9%** |
| `decoding_duration`, с (128 токенов) | 24.687 | 21.296 | -3.391 с |
| `run.wait()`, мс/токен (steady) | 172.46 | **148.48** | **-24.0 мс (-13.9%)** |
| `lm=`, мс/токен (steady) | 11.21 | **8.77** | **-2.44 мс** |
| `total`, мс/токен (steady) | 193.66 | **166.93** | **-26.7 мс (-13.8%)** |
| `seq` / `add` / `cmds` / `create`, мс | 5.00 / 3.01 / 1.99 / 1.75 | 4.80 / 2.93 / 1.87 / 1.52 | — |

Промежуточный замер только kernel-варианта (без нового `lm_head`, xclbin из
`decode_layer_plane4`) дал `wait` 145.78 мс и 6.014 tok/s, т.е. основной вклад дал именно
32-мерный внутренний цикл; финальный installed-прогон с `decode_switches_plane4` xclbin и
новым `lm_head` показывает 6.010 tok/s (разброс в пределах шумов прогрева/питания).

### 5.2 Короткий контекст

| Сценарий | Ответ | `decoding_speed_tps` | `lm=`, мс | `total`, мс |
|---|---:|---:|---:|---:|
| Baseline (`d7904a2a` / Phase 5 audit) | `Paris` | 11.59 | ~11.2 | ~86–91 |
| Финал, `lm_head` на NPU (`p5_audit_final_short_installed`) | `Paris` | **11.72** | 8.48 | 83.14 |
| Финал, `17*23` (`p5_audit_final_math_installed`) | `391` | **11.43** | — | — |

На коротком контексте ускорение небольшое, потому что decode-время доминируется
не-attention частями; на длинном контексте выигрыш от `qk_p4_dec`/`attn_tail_p4_dec` растёт
линейно с `nk` глобальных слоёв (плюс постоянная экономия ~2.4 мс/токен от `lm_head`).

### 5.3 Fail-safe проверки

- `INKLING2_NPU_LMH=0`: лог `lm_head on the host (INKLING2_NPU_LMH=0)`, `Paris`, 11.60 tok/s.
- `lm_head.xclbin` удалён из `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/` на время прогона:
  лог `lm_head on the host (HRX: .../lm_head.xclbin not found)`, `Paris`, 11.24 tok/s;
  после теста файл восстановлен (MD5 `ab604...`).
- Все прогоны завершались `CLEAN`, без `[hrx][ERROR]`, `DEADLINE_EXCEEDED` и оставшихся процессов.

## 6. Изменённые файлы

- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_lm_head.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_lm_head.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu_detail.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/tools/inkling2_lm_head_probe.cpp`
- `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/kernel/glue.hpp`
- `flm-dev-kit/FLM_Xclbin/kernel_assignment.json`
- `flm-dev-kit/FLM_Xclbin/kernel_assignment.md`
- `src/xclbins/Inkling-2-Mini-NPU2/decode_plane4.xclbin`
- `src/xclbins/Inkling-2-Mini-NPU2/inkling2_decode_plane4.switches`
- `src/xclbins/Inkling-2-Mini-NPU2/lm_head.xclbin` (новый)

Проверки: `python3 .github/script/ci/devkit_check.py` — `devkit_check: ok`;
`git diff --check` — чисто; `libinkling2_npu.so` и все xclbin/switches синхронизированы с
`~/0.17-tq4`.

## 7. Логи

- `/tmp/opencode/p5_audit_ctrl_after_740.log` — baseline длинного контекста.
- `/tmp/opencode/p5_audit_final_short_installed.log` — финальный короткий `Paris`.
- `/tmp/opencode/p5_audit_final_math_installed.log` — финальный короткий `17*23`.
- `/tmp/opencode/p5_audit_final_long_installed.log` — финальный длинный `prompt_tokens=8907`.
- `/tmp/opencode/p5_audit_lmh_off_short.log`, `/tmp/opencode/p5_audit_lmh_missing_short.log` —
  fail-safe прогоны.
- `/tmp/opencode/i2lmprobe_hrx.log` — HRX-проба `lm_head`.
- `/tmp/opencode/m2_gate_final.log` — M2 gate.
- `/tmp/opencode/final_kernel_build.log`, `/tmp/opencode/decode_switches_plane4_build.log` —
  пересборка артефактов.
