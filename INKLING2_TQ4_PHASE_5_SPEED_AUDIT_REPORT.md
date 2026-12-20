# Inkling2 TQ4 Phase 5 — аудит скорости decode на HRX NPU

Ветка: `tq4-inkling2`  
Исходный HEAD: `b40f1cb6` («TQ4 Inkling2: Phase 5A HRX port of decode and verify»)

## 1. Итог

Причина деградации decode на длинном контексте — **не `build_executable` и не лишний
`sync`/`store_state`**, а время ожидания NPU (`run.wait()`), которое линейно растёт с
`p` из-за медленного декодирования 4-битных кодов KV в ядре attention
`decode_layer_plane4` (`kernel/glue.hpp` / `kernel/tq4_aie.h`).

Исправление в ядре plane4-attention (переиспользование декодированного ключа для
3 query-head и декодирование 16 dims за один вызов через byte→centroid-pair таблицу)
сократило `run.wait()` на `p ≈ 8907` с **351.4 мс до 172.5 мс** и ускорило decode
на контрольном замере (`prompt_tokens = 8907`, `max_tokens = 128`) с
**2.70 до 5.18 tok/s (×1.92)**. Короткий контекст не пострадал (~11.5 tok/s).

## 2. Локализация узкого места

Замеры сняты через env-gated инструментацию `INKLING2_DECODE_TIME=1`
(`inkling2_npu.cpp` / `inkling2_fused.cpp`), один HRX-stream, plane4,
`-c 65536`, `OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0`; первое значение — первый
токен после `load_state` (включает первый H2D flush `gl`), остальные — steady state.

### 2.1 До исправления, `p = 8907`, steady state (усреднение по 127 токенам)

| Этап | мс/токен |
|---|---:|
| `begin_token` + `sync_to_device` (пометка dirty, 14.47 МБ io) | 0.73 |
| `prepare/add_steps` | 3.04 |
| `cmds2seq` | 1.99 |
| `build_executable` (`create_run`) | 1.72 |
| `run.start` (H2D flush io + dispatch) | 1.06 |
| **`run.wait()` (исполнение на NPU)** | **351.42** |
| `sync_from_device` (XZ, 4608 Б) | 0.004 |
| host `lm_head` | 10.94 |
| **Итого на токен** | **373.2** |

На коротком контексте (`p ≈ 30`, тот же билд/xclbin): `total ≈ 90 мс`,
`wait() ≈ 67–70 мс`, `create_run ≈ 1.5 мс`, `seq ≈ 4.5 мс`, `lm_head ≈ 11.5 мс`.
То есть рост с 90 до 373 мс даёт **только `run.wait()`** (+284 мс).

Проверка гипотез из аудита:

- `build_executable` (`hrx_amdxdna_executable_create`) — **~1.5–2.0 мс и не растёт с `p`**.
  На каждый токен создаётся один executable на весь 48-application run (два
  `npu_app` чередуются); `FLM_EXE_STATS` показывает `words=835689` и на `p=73`,
  и на `p=8907`: длина TXN от `p` не зависит, меняются только immediate-значения
  адресов/размеров BD. Кэширование/bucketing TXN ничего бы не дали.
- `sync_to_device`/`sync_from_device`/`store_state` — не на каждом токене:
  `begin_token` только помечает `io` dirty, фактический H2D flush 14.47 МБ
  (не 3.5 ГиБ) занимает ~1 мс в `run.start`; `store_state` вызывается только при
  уходе с устройства. Полный `gl` (~3.5 ГиБ на `-c 393216`) при save/load state
  заливается один раз при входе в NPU-decode.
- Для сравнения: bf16 decode (`decode.xclbin`, `FLM_TQ4=0`) на `p = 8877` даёт
  `wait() ≈ 67 мс` (почти не растёт с `p`) и 8.6 tok/s — т.е. проблема именно в
  plane4-ядре, а не в HRX/диспетчеризации.

### 2.2 Подтверждение standalone-замером attention

Отдельный HRX-стенд `OP_ATTN` (`decode_plane4.xclbin`) на `p = 8877`:

| Приложение attention | до фикса | после фикса |
|---|---:|---:|
| SWA-слой (`nk = 1024`) | 2.97 мс | 1.34 мс |
| global-слой (`nk = 8877`) | 23.20 мс | 9.01 мс |

В одном токене 8 global-приложений и 40 SWA-приложений: `8 × 23.2 + 40 × 2.97 ≈ 305 мс`
до фикса и `8 × 9.0 + 40 × 1.34 ≈ 126 мс` после; разница совпадает с изменением
`wait()` в движке.

## 3. Первопричина и исправление

В `kernel/glue.hpp` (`qk_p4_dec`) для каждого из 8 ключей в 16-ключевом carrier:

1. `decode8()` декодировал 4 байта кода в 8 bf16 через 8 скалярных загрузок
   таблицы `CB4_BITS`;
2. это делaлось **трижды на ключ** (цикл `for h in 0..3` снаружи от `for d`), т.е.
   один и тот же K-вектор декодировался и умножался на rms по три раза;
3. `attn_tail_p4_dec` также вызывал `decode8` дважды на 16 dims.

На `p = 16 000` суммарно это десятки миллионов скалярных LUT-загрузок в
latency-critical пути global attention, что и давало сотни миллисекунд на токен.

Изменения в ядре:

- `kernel/tq4_aie.h`: `decode8` заменён на `decode16()` — 8 байт кодов → 16 bf16
  через общую таблицу `flm::tq4::cb_pair_table` (одна загрузка на две размерности,
  затем `aie::vector_cast<bf16>`).
- `kernel/glue.hpp`, `qk_p4_dec`: `for d` вынесен наружу, декодирование и
  rms-масштабирование K выполняются один раз на 16-dim чанк и переиспользуются для
  трёх query-head (`acc0/acc1/acc2`).
- `kernel/glue.hpp`, `attn_tail_p4_dec`: `decode16()` вместо двух `decode8()`.
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu`: добавлена env-gated диагностика
  `INKLING2_DECODE_TIME=1` (таймеры `add/cmds/create/start/wait/sync/lm`), на
  поведение без переменной не влияет.

Сериализация через `hrx::stream_mu()` не менялась.

## 4. Контрольный замер до/после

Конфигурация: plane4 (`FLM_TQ4=1 FLM_TQ4_PLANE4=1`), `-c 65536`, один и тот же
инструментированный `libinkling2_npu.so`, менялся только `decode_plane4.xclbin`.

| | До фикса | После фикса |
|---|---:|---:|
| `prompt_tokens` | 8907 | 8907 |
| `completion_tokens` | 128 | 128 |
| `decoding_duration`, с | 47.462 | 24.687 |
| **`decoding_speed_tps`** | **2.6969** | **5.1849** |
| Ускорение decode | — | **×1.92** |
| `run.wait()`, мс/токен (steady) | 351.42 | 172.46 |
| `total`, мс/токен (steady) | 373.2 | 193.6 |

Короткий контекст после фикса: `What is 17*23?` → `'391'` (11.59 tok/s),
`What is the capital of France?` → `'Paris'` (12.04 tok/s);
до/после short-context практически без изменений (11.48 → ~11.6–12.0 tok/s).

## 5. Проверки

- Standalone POC `OP_ATTN` plane4, `p=100`/`p=101`: **PASS** vs CPU reference
  (`ring_mismatch=0`, `rec_bad=0`, `O_rel=1.85e-2 / 2.01e-2`).
- Новый `decode_plane4.xclbin` прогнан в POC и в движке на `p=8877`/`8907`;
  ошибок/зависаний нет, `CLEAN`.
- `python3 .github/script/ci/devkit_check.py`: **ok**.
- `libinkling2_npu.so` пересобран (`FLM_USE_HRX=1 make -j8 CXX=g++-15`) и
  обновлён в `~/0.17-tq4/lib/libinkling2_npu.so`.

## 6. Изменённые файлы и артефакты

- `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/kernel/glue.hpp`
- `flm-dev-kit/FLM_Xclbin/Inkling2/decode_layer_plane4/kernel/tq4_aie.h`
- `src/xclbins/Inkling-2-Mini-NPU2/decode_plane4.xclbin` (MD5
  `a668b8d696993c75a93c41d0af4457f3`; ранее `a49a62bbf2fc0ec497f21ac24545c4e8`;
  также обновлён `~/0.17-tq4/xclbins/Inkling-2-Mini-NPU2/decode_plane4.xclbin`)
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_fused.hpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_fused.cpp`
- `flm-dev-kit/FLM_DLL/detail/inkling2_npu/inkling2_npu.cpp`
- Бинарный артефакт: `libinkling2_npu.so` MD5 `612f37bd0337c10ad0606971459401bc`
  (`flm-dev-kit/FLM_DLL/build/lib/` и `~/0.17-tq4/lib/` совпадают)

Примечание: XRT-совместимые `.switches` для plane4 не пересобирались и в HRX-пути
не используются (HRX Phase 5A работает с `decode_plane4.xclbin` напрямую).
