# Croft local-model OpenAI wire — agreed fix spec

Status: agreed between the Croft side (Claude) and the FastFlowLM side.
Scope: the local-model provider (`[fastflow]` in
`~/.config/croft/providers.toml`), OpenAI/Anthropic request building,
sampler parameter pass-through, and the FastFlowLM compatibility shim.

---

## 1. Symptom

Same Croft session, same system prompt and task, two model tags, two body
shapes. The first is what reached FastFlowLM's `/v1/chat/completions`:

```json
{
  "max_tokens": 16384,
  "messages": [ { "role": "user", "content": "Your partner invoked you ... --- END BUFFER ---" } ],
  "model": "qwen3.8-dflash2:27b",
  "stream": true,
  "system": "You are pair-programming INSIDE the croft editor: ... (4726 bytes) ... You have no tools: everything you need is in the message."
}
```

That is the **Anthropic** shape. On the OpenAI wire a top-level `system` is an
unknown field; OpenAI-compatible servers ignore it, so the entire Croft system
prompt is silently dropped. The second body (same client) is the correct
OpenAI shape:

```json
{
  "max_tokens": 16384,
  "messages": [
    { "role": "system", "content": "You are pair-programming INSIDE the croft editor: ..." },
    { "role": "user", "content": "Your partner invoked you ... --- END BUFFER ---" }
  ],
  "model": "qwen3.8-mtp:27b",
  "stream": true
}
```

Croft's autodetect tries `/v1/messages`, gets a route-level 404 from FastFlowLM,
and falls back to `/v1/chat/completions` — but it switches only the **path**, not
the **body**. No `tools` are sent in either body.

---

## 2. Claude's counter-proposal (as received)

- Return HTTP 400 for unknown request fields.
- Move body building into a pure function
  `request_body(api, model, system, messages, cap, ...)` and cover acceptance
  points 1–3 with tests:
  - OpenAI body: no top-level `system`; `messages[0]` is the system message; no
    system message is invented when there is no system prompt.
  - Anthropic body (if implemented): top-level `system`, `max_tokens`,
    `anthropic-version`; no `system` role in `messages`.
  - Fallback test: assert the **second** request's body.
- Rule 3 (never add a second system message) as a defensive check.
- Sampler parameters `temperature`, `top_p`, `top_k`, `seed` in
  `providers.toml`, `--*` flags and `CROFT_PAIR_*`, stored in the tuning record
  the same way as `max_tokens`.
  - OpenAI wire: `temperature`, `top_p`, `seed` (standard fields); `top_k`
    only when explicitly set.
  - Anthropic wire: `temperature`, `top_p`, `top_k`; no `seed`.
- Point 5: the client cannot guarantee byte-identical output; the test asserts
  only that `temperature` is present in the body.

---

## 3. Review and corrections (FastFlowLM side)

### 3.1 Do not reject all unknown fields by default

A literal "any unknown top-level field -> 400" breaks many OpenAI clients
(`stream_options`, `user`, `metadata`, `n`, `logprobs`, `top_logprobs`, `stop`,
`response_format`, `service_tier`, `store`, `modalities`, `reasoning_effort`, ...).
The OpenAI spec does not require rejecting unknown fields; vLLM/llama.cpp ignore
them.

Two-tier policy instead:

- **Default**: ignore unknown fields (OpenAI-compatible), as today.
- **Strict mode** (`FLM_STRICT_UNKNOWN_PARAMS=1` / `--strict-params`): 400 for
  any field outside the route's allowed set. Enabled in CI/tests to catch this
  class of bug.
- **`system` specifically**: unconditional transition. Warn now (shim), then
  reject with the OpenAI error shape and a precise message:

  ```json
  {"error":{"message":"Unrecognized request argument supplied: system","type":"invalid_request_error","param":null,"code":null}}
  ```

  The allowed set has to be maintained per route
  (`/v1/chat/completions`, `/v1/responses`, `/api/chat`); that is why strict
  mode is not the default.

### 3.2 `request_body` contract

The pure function returns the whole request, not only the body:

```text
request_body(Wire api, model, system, messages, tuning, tools?, stream)
    -> { path, headers, body }
```

Corrections:

- **`anthropic-version` is an HTTP header, not a body field** (default
  `2023-06-01`). Anthropic also uses `x-api-key`, not `Authorization: Bearer`
  (gateways often accept both; the native client should use `x-api-key`).
- **`cap` is wire-specific**: OpenAI `max_tokens` (or
  `max_completion_tokens` for newer models), Anthropic required `max_tokens`,
  Responses `max_output_tokens`. One mapping function, not three copies.
- **Responses**: the system prompt maps to the top-level `instructions`, not to
  a message.
- **`tools`**: today absent, but the builder must decide explicitly (map to the
  wire's tool shape or fail loudly); silent dropping would repeat this bug.
- **`stream`**: present in both bodies, but `stream_options` is OpenAI-only and
  the SSE event shape differs; the response parser is wire-specific too.

Tests 1–3 are accepted, plus:

- **Rule 3**: system message already first + top-level `system` -> exactly one
  system message; document and test the precedence (the message wins, the
  top-level field is dropped with a warning).
- **Golden tests for both bodies**: presence/absence of `system`, `seed`,
  `top_k`, and `anthropic-version` (in headers), not only "role is first".
- **Fallback test**: a mock returns 404 for `/v1/messages`; the second request
  goes to `/v1/chat/completions` with the **OpenAI body**; assert path and body.
  Also cache the wire probe per `base_url`/provider instead of probing each turn.

### 3.3 Sampler parameters per wire

| parameter | OpenAI Chat | OpenAI Responses | Anthropic |
|---|---|---|---|
| `temperature` | yes | yes | yes (0..1) |
| `top_p` | yes | yes | yes |
| `top_k` | **non-standard** (vLLM/llama.cpp extension); only when explicitly set and the provider supports it | same | yes |
| `seed` | yes, **best-effort**, not a determinism guarantee | yes | **no**, do not send |
| `presence_penalty` / `frequency_penalty` | yes | yes | no |
| `max_tokens` | `max_tokens` / `max_completion_tokens` | `max_output_tokens` | required `max_tokens` |

Add `presence_penalty` / `frequency_penalty` to the tuning: Qwen3.8-MTP
defaults to **presence_penalty = 1.5**, which materially changes output; without
it "temperature 0" still does not reproduce the reference.

`top_k` on the OpenAI wire only when explicitly configured (Claude's rule is
right); on Anthropic it is a normal field.

### 3.4 Point 5

Agreed for the client unit test: it can only assert field presence/absence;
`seed` is best-effort and `temperature=0` is not a formal contract.

An optional integration test is still useful: on FastFlowLM,
`temperature=0, top_k=1` produced byte-identical streaming output and the same
acceptance (2.59) in two runs. Mark such a test informational for providers
that do not guarantee determinism.

---

## 4. Final acceptance spec

1. **Serializer, OpenAI wire**: with a system prompt, no top-level `system`;
   `messages[0].role` is `system` (or `developer`); without a system prompt, no
   system message is invented; `top_k` absent unless explicitly set; `seed`
   present only when set.
2. **Serializer, Anthropic wire**: top-level `system` (string or text blocks);
   no `system` role in `messages`; `max_tokens` present; `anthropic-version`
   header present; no `seed`; `top_k` allowed.
3. **Fallback**: after a 404 on `/v1/messages`, the second request is
   `/v1/chat/completions` with the OpenAI body (verified on the wire).
4. **Rule 3**: an existing system message wins; a duplicate is never inserted.
5. **Sampler**: each wire receives only its supported fields; `top_k` on OpenAI
   only when explicit; `presence_penalty`/`frequency_penalty` forwarded where
   supported.
6. **End-to-end**: against a server that ignores unknown top-level fields, the
   model sees the system prompt (assert the recorded body, `prompt_tokens`, or
   an instruction the model cannot ignore).
7. **No regression**: Anthropic sessions (Claude wire) unchanged.
8. **History**: each request carries the current buffer exactly once; older
   copies of the same buffer are trimmed, not resent. A multi-turn session
   stays inside the server's context (`new prompt + held < MAX_L`).
9. **Language**: when a language directive is configured, the answer is in
   that language and keeps the NOTE/EDIT protocol; the directive reaches the
   system prompt (or Croft's `context`/`task` is proven to be applied there).

---

## 5. FastFlowLM side

- Compatibility shim is committed (`4fd167df`): an Anthropic-style top-level
  `system` is adopted as the first message with
  `[WARN] non-standard top-level "system" (Anthropic shape); use messages[role=system]. Accepted for now; this will become a 400 once clients pin the OpenAI wire.`
  Verified: the Anthropic body and the OpenAI body produce byte-identical
  answers on the 8 044-token Croft prompt at `temperature: 0`.
- **TODO**: once Croft pins the OpenAI wire, replace the shim with the 400
  above (specific to `system`). Optional `FLM_STRICT_UNKNOWN_PARAMS=1` for the
  broader check.
- Supported sampler fields today: `temperature`, `top_p`, `top_k`, `min_p`,
  `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`.

---

## 6. Context and history (the OpenAI wire is stateless)

The Chat Completions wire is stateless: every request carries the whole
conversation. FastFlowLM keeps no server-side session — its `/v1/responses`
adapter explicitly refuses `previous_response_id` and `conversation` with
"not supported; send the complete history in input". The engine's prefix cache
only skips recomputation; it does **not** let the client omit the prompt.

So "do not send the file again" can only mean **do not keep a second copy of
it**:

- the newest user message carries the current buffer (Croft's `--- CURRENT
  BUFFER ---` block);
- older user messages that carried the **same** full buffer are redundant and
  must be trimmed together with their assistant replies if those add no state;
- never send only "buffer unchanged" without the buffer unless a stateful API
  is used and the server supports it (it does not today);
- trimming must respect the server's context (`context` in Croft = `-c` on the
  server); the engine rejects `total_tokens + new_tokens >= MAX_L` with a 400.

Observed failure: `system` + `user` (buffer, ~8k) + `assistant` + `user` (the
same buffer, ~8k) = 16 650 new + 1 089 held > 16 000 (`-c 16000`). Keeping one
copy (~8.4k) fits; alternatively raise `-c` to 32768 and set Croft's `context`
to match.

If a turn ever ends in a tool call, the next turn must carry the proper `tool`
result message (OpenAI wire) rather than a plain assistant message containing
the `<tool_call>` text; with no tools advertised (the Croft local addendum
says "You have no tools"), the model should not emit one at all.

## 7. Answer language

The Croft task is Russian, but the temperature-0 runs answer in English.
Controlled experiment (`temperature: 0, top_k: 1`, the same 8 044-token
prompt, `qwen3.8-mtp:27b`):

| prompt | FastFlowLM (rebuilt) | stock 0.14 |
|---|---|---|
| short Russian question, no system | Russian | Russian |
| Croft user message, no system | Russian | Russian |
| Croft user message + English system | English | English |
| + system ending with a Russian directive | Russian, NOTE protocol | — |

So:

- the model follows Russian when the prompt is Russian; this is **not** a
  FastFlowLM regression — stock 0.14 behaves identically;
- the 4 716-char English system prompt outweighs the single Russian task line
  and flips the answer to English at temperature 0;
- dropping the system prompt fixes the language but loses the NOTE/EDIT
  protocol (the no-system answer was a plain markdown list);
- an explicit directive at the **end of the system prompt** fixes both:

  ```
  Отвечай по-русски. Все аннотации NOTE и комментарии — на русском языке.
  ```

Croft carries per-session instructions in the workspace file
`.croft/pair.md`; it renders them into the system prompt between
`--- PROJECT INSTRUCTIONS (.croft/pair.md, written by your partner) ---` and
`--- END PROJECT INSTRUCTIONS ---`, right before the local-model addendum.
That is where the language/style directive belongs. Verified in a live Croft
run (`qwen3.8-dflash2:27b`, `temperature 0`, 8 194-token prompt): Russian NOTE
review, no `EDIT`, no refactoring patches. Tested text:

```
ЯЗЫК ОТВЕТА — ТОЛЬКО РУССКИЙ, независимо от языка system prompt, задачи
и температуры. Не начинай ответ по-английски. Служебные слова NOTE/EDIT/END,
заголовки фенсов и код не переводи.
Не утверждай баг, если не проверил по коду/API; сомнительное оформляй как вопрос.
Не предлагай рефакторинг, переписывание кода или готовые патчи без прямой
просьбы — только аннотации к конкретным строкам.
```

The per-session settings file
`~/.local/state/croft/pair/<hash>.pair.json` is separate:

```json
{"base_url":"http://127.0.0.1:52625/v1","context":null,"enabled":true,
 "max_tokens":16384,"model":"qwen3.8-mtp:27b","name":"fastflow",
 "provider":"local","task":null,"timeout":3600}
```

`context` there is the numeric context window (Croft's CLI describes `CONTEXT`
as "the local model's context window in tokens, e.g. 131072"); do **not** put
the language text there. Keep it equal to the server's `-c`.

Do not rely on temperature sampling for the language: at temperature 0 the
model deterministically picks English with the English system prompt. For the
128k English case, also check whether the pre-existing context-length bug
dropped or truncated the Russian task (the logged body/`prompt_tokens` shows
whether it is really there).

## 8. Work order

1. **Wire first**: pure `request_body` + tests 1–4, 6–7 (unblocks the system
   prompt).
2. **Sampler second**: tuning plumbing in `providers.toml` / `--*` /
   `CROFT_PAIR_*`, per the table; then test 5.
3. **FastFlowLM** flips the shim to 400 only after the Croft fix ships.
