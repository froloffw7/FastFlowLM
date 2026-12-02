# Croft edit protocol

Version: **1.0**
Status: **accepted for ask/edit turns**. Review mode (file in `system`) is
deferred pending maintainer approval; it is not part of this version's active
behaviour.

This document is normative for the model-facing fence protocol and for the
editor's application rules. The prompt and the editor MUST ship together: a
model that follows this document and an editor that implements it are one
protocol version. Do not mix the old "model shifts its own later fences"
semantics with this one in the same turn.

---

## 1. Terms

- **Turn** — one assistant response to one user message.
- **Snapshot `S_f`** — the content of file `f` as presented in the latest user
  message (`--- CURRENT BUFFER ---` block) at the start of the turn. The
  snapshot is immutable for the turn. If `f` is not in the snapshot, `S_f` is
  empty.
- **Current buffer `C_f`** — the editor's file content after every applied edit
  (model and user) so far in the turn.
- **Fence** — a complete `EDIT` or `NOTE` block between its header and
  `<<<END>>>`.
- **Op** — one applied edit, recorded in `S_f` coordinates:
  `(s0, s1, new_len, seq, state)`. For an insertion `s0 == s1`.
- **Note** — an annotation anchored to a snapshot row. Notes never change a
  buffer.

The model has no tools. Everything it needs is in the messages it receives.

---

## 2. Coordinate space

1. All fence and note coordinates are **0-based character positions**, not byte
   offsets. Start is inclusive, end is exclusive.
2. A character is a Unicode scalar value (code point). Grapheme clusters may
   contain several characters; the editor converts its internal offsets to and
   from code points.
3. Model coordinates are in **the snapshot `S_f` at the start of the turn**,
   per file. They are not in the current buffer and not in the snapshot after
   an earlier fence.
4. The model MUST NOT compensate for its earlier fences. The editor applies
   fences in stream order and shifts coordinates itself.
5. The buffer shown to the model is **LF-normalised**. If the file uses CRLF,
   the editor normalises the snapshot to LF for coordinates and maps the edit
   back to the file's line endings when applying it. Inserted LF is converted
   to the file's dominant line ending. Columns never count a hidden `\r`.
6. In prose the model addresses the partner's **1-based gutter** line
   (`row N` is gutter line `N + 1`). Fence headers, `NOTE` rows, and the `N|`
   prefixes in the snapshot stay **0-based**.

The snapshot format is editor-defined but MUST expose, for every file, the
file path and the text with line labels. In the single-file form:

```text
--- CURRENT BUFFER (path/to/file) ---
0|first line
1|second line
--- END BUFFER ---
```

The `N|` prefix is a label, not content. Columns count from the first character
after the first `|` on the line. A `|` inside the line content is content; only
the first `|` is the separator.

---

## 3. Fence grammar

### 3.1 EDIT, whole-line form (preferred for local models)

```text
<<<EDIT path/to/file:START_ROW-END_ROW>>>
replacement lines
<<<END>>>
```

- `START_ROW` and `END_ROW` are 0-based and **inclusive**.
- The replaced range is every whole line from `START_ROW` through `END_ROW`,
  including the line terminator after each replaced line except at end of file.
- The body is inserted verbatim. The model SHOULD emit complete lines and leave
  the newline that separates the body from `<<<END>>>`.
- A one-line replacement is `FILE:N-N`.

### 3.2 EDIT, character form

```text
<<<EDIT path/to/file:START_ROW:START_COL-END_ROW:END_COL>>>
replacement text
<<<END>>>
```

- Four integers are mandatory: `START_ROW`, `START_COL`, `END_ROW`, `END_COL`.
- `START_COL` and `END_COL` are character positions within their lines, 0-based,
  counting from the first character after the `N|` label.
- The range is `[START_ROW:START_COL, END_ROW:END_COL)`: start inclusive, end
  exclusive.
- `START_ROW == END_ROW` is a single-line edit.
- For an insertion without deleting, use a zero-width range
  (`START == END`).
- A header without exactly four integers is ignored as plain text.

### 3.3 NOTE

```text
<<<NOTE path/to/file:ROW>>>
remark
<<<END>>>
```

- `ROW` is 0-based and names a row in `S_f`.
- A note never changes a buffer. The editor pins it to the mapped current row
  for display, and marks it stale if that row no longer exists.
- Notes are allowed in ask turns and in comment-only/yielded turns.

### 3.4 Common rules

- The header and `<<<END>>>` each sit alone on their own line. A header ends
  with exactly three `>` characters.
- The body is applied verbatim: real code or note text only, no markdown
  fences, no protocol commentary.
- Everything outside a fence is commentary and never changes a buffer.
- `path/to/file` is workspace-relative. Absolute paths, `..`, and paths that
  escape the workspace MUST be rejected (`path`).
- A turn may contain several fences. Every fence's coordinates are still in
  the same turn-start snapshot; later fences do not shift because of earlier
  ones.
- If the same file appears in several fences, all use the same `S_f`.

---

## 4. Editor state and mapping

For every file touched in the turn the editor keeps:

```text
S_f          immutable snapshot
C_f          current buffer
ops_f        ordered list of applied ops in S_f coordinates
```

An op is `{ s0, s1, new_len, seq, state }`, where `seq` is a monotonic
application sequence number and `state` is `applied`, `stale`, or `rejected`.
`delta = new_len - (s1 - s0)`.

Because overlapping model ops are rejected, the applied model ops are
disjoint. Insertions are zero-width and may share a position; `seq` defines
their order.

### 4.1 Mapping a snapshot position to the current buffer

For a snapshot position `p`:

```text
C_R(p) = p + sum(delta of ops with s1 <= p)      // right affinity
C_L(p) = p + sum(delta of ops with s1 <  p)      // left affinity
```

- `C_R` includes insertions and replacements that end at `p`.
- `C_L` excludes them.
- The mapping is defined for positions outside the interior of a non-zero
  applied op. A fence whose start or end falls strictly inside such an op is
  rejected as `overlap`; it never needs an interior mapping.

### 4.2 Affinity rules

- New **insertion** at `p`: use `C_R(p)`. It goes after every insertion
  already applied at `p`; the second same-position insertion follows the first.
- New **replacement/deletion** `[a, b)`: start at `C_R(a)`, end at `C_L(b)`.
  - Text inserted earlier exactly at `a` stays before the replacement.
  - Text inserted earlier exactly at `b` stays after the replacement.
  - A replacement never consumes text that a previous op inserted at its
    boundaries.

### 4.3 Overlap rules

For a new `EDIT` with snapshot range `[a, b)`:

- `b > a` (replacement/deletion):
  - Reject (`overlap`) if any applied non-zero op `[c, d)` satisfies
    `a < d && b > c`.
  - Reject (`overlap`) if any applied zero-width op at `p` satisfies
    `a < p && p < b` (strictly inside).
  - A zero-width op at `a` or `b` is a boundary, not an overlap; the affinity
    rules above apply.
- `a == b` (insertion):
  - Reject (`overlap`) if any applied non-zero op `[c, d)` satisfies
    `c < a && a < d` (strictly inside).
  - A zero-width op at `a` is allowed; the new insertion follows it.
  - An insertion exactly at the boundary of a non-zero op is allowed and is
    placed before or after according to the affinity rules.
- Any intersection with a `stale` interval is rejected as `stale_range`; do not
  guess a partial application. An insertion exactly at a surviving stale
  boundary MAY be allowed only if the editor can map it unambiguously.

The editor MUST reject the whole fence; it MUST NOT trim, clamp, or partially
apply it.

### 4.4 Applying an EDIT

1. Parse the header. Resolve the whole-line or character range to `S_f` offsets.
   Validate row/column bounds, `start <= end`, file path, and snapshot presence.
2. Run the overlap/stale checks from 4.3. On failure, reject the fence with the
   reason and apply nothing.
3. Map with the affinity rules: `ca = C_R(a)`, `cb = C_L(b)` (for an insertion
   `ca = cb = C_R(a)`).
4. Replace `C_f[ca:cb)` with the body. For an insertion, insert at `ca`.
5. Append `{ a, b, body_length, next_seq, applied }` to `ops_f`.
6. Seal the fence at `<<<END>>>`.

### 4.5 Streaming

The normative final state is the same as applying the full fence atomically.
The editor MAY apply the body incrementally for live display. If it does:

- the target range is resolved at the header;
- the partial body extends the replacement at its mapped end;
- no later fence can start until `<<<END>>>`, so a provisional op does not
  affect another fence;
- if a user edit or any other conflict touches the target or the partial body,
  the editor MUST roll back the partial replacement, keep the user's edit, and
  reject the fence (`stale_range` or `overlap`);
- at `<<<END>>>` the op is sealed with the final body length.

An editor that prefers atomic application MAY show the body as a preview and
mutate the buffer only at `<<<END>>>`.

### 4.6 Whole-line conversion

For `START_ROW-END_ROW`:

```text
s0 = line_start[START_ROW]
s1 = line_start[END_ROW + 1]   if END_ROW + 1 exists
s1 = file_size                 otherwise
```

The range includes the newline after each replaced line except at end of file.
The body is inserted verbatim; the model is responsible for the trailing
newline that keeps the following line separate.

For the character form:

```text
s0 = line_start[START_ROW] + START_COL
s1 = line_start[END_ROW]   + END_COL
```

`START_COL`/`END_COL` are code-point offsets within the line; `\r` is not
present in the LF-normalised snapshot.

---

## 5. User edits during the turn

User edits are authoritative. They change `C_f`, not `S_f` directly.

When the user edits `C_f[u:v)`:

1. Apply the user edit to `C_f`.
2. Convert `[u:v)` back to `S_f` with the inverse of the current mapping.
3. If the edit is entirely in snapshot-derived text, record it as an op on the
   corresponding `S_f` range.
4. If it touches text inserted by the model:
   - mark the intersecting model op(s) `stale`;
   - supersede/merge the affected `S_f` interval into the user's op so the same
     delta is not counted twice;
   - future model fences intersecting that interval are rejected as
     `stale_range`.
5. If the user edit is before/after all model ops, only the delta list changes;
   the mapping shifts normally.
6. If a user edit happens while a fence body is streaming:
   - if it touches the fence target or its partial body, roll back the partial
     body and reject the fence (`stale_range`/`overlap`);
   - otherwise the fence continues and later fences see the updated mapping.

The next turn's snapshot is the buffer after the user's edits. The model does
not see them during the current turn; it sees them in the next user message.

---

## 6. Errors and feedback

Error codes:

| code | meaning |
|---|---|
| `bad_header` | malformed header, wrong number of integers, missing `>>>` |
| `path` | absolute path, `..`, or escape from the workspace |
| `unknown_file` | file is not in the snapshot and is not a create |
| `invalid_range` | row/column/start-end out of bounds |
| `overlap` | range intersects an already applied model op |
| `stale_range` | range intersects text deleted/changed by the user |
| `partial_body` | a streaming body was rolled back because its target changed |

The editor cannot return an error to the model in the same streamed response:
the response is one output. It MUST:

- reject the fence and apply nothing (or roll back a partial body);
- show the reason to the user in the Output/status line;
- append a short note to the conversation history for the next turn, for
  example:

  ```text
  [croft-protocol] rejected EDIT path/file:12:4-12:9 reason=stale_range
  ```

- continue applying subsequent fences. Because all coordinates are in the
  turn-start snapshot, a rejected fence never shifts later fences. A later
  fence that depended on the rejected one will fail its own overlap/stale check
  and produce its own note; the model receives a consistent set of errors next
  turn.

The editor MUST NOT silently clamp, merge, or "best effort" an invalid range.

---

## 7. Multiple files

- The editor keeps a separate `S_f`, `C_f`, and `ops_f` per file.
- A fence's `FILE` selects the state; paths are normalised and validated.
- A file absent from the snapshot has an empty `S_f`; only an insertion at
  `0:0` (create) is legal. A replacement/deletion in an absent snapshot is
  `unknown_file`/`stale_range`.
- A fence never edits across files; split it into one fence per file.
- Notes are per file and use that file's snapshot rows.

---

## 8. Notes and display

- `NOTE FILE:ROW` is anchored to `S_f` row `ROW`.
- Notes never mutate `C_f`.
- The editor maps the snapshot row to the current row for display. If the row
  was deleted or superseded by a user edit, show the note as stale (or attach
  it to the nearest surviving boundary only if the UI can do so without
  implying an exact anchor).
- The model's prose uses 1-based gutter line numbers; fence/note coordinates
  stay 0-based.

---

## 9. Review mode (deferred)

This version does not implement review mode. It is listed here so the protocol
has one place for the decision.

When approved by the maintainer, review mode will:

- put the review buffer/file in `system`;
- discard `EDIT` fences and accept only `NOTE`;
- use the same turn-start snapshot coordinates (the system snapshot);
- rely on the backend's prefix cache for the immutable review buffer.

Until that approval, the editor MUST NOT treat a review task as this mode; a
task that says "no edits" still uses the normal ask/edit rules, with the user's
instruction as the authority.

---

## 10. Prompt contract

The system prompt MUST contain the following semantics:

- all `EDIT` and `NOTE` coordinates are relative to the turn-start snapshot,
  per file;
- the editor applies fences in stream order and shifts them;
- the model must not compensate for earlier fences;
- the body is verbatim; comments stay outside fences;
- whole-line edits are preferred for local models;
- a rejected fence may be reported in the next turn; the model should retry
  with the snapshot of that turn.

The sentence

```text
If you emit several fences in one reply, later fences must use coordinates
that account for your earlier fences' changes.
```

MUST NOT appear in this protocol's prompt. It belongs to the old, superseded
semantics.

The local-model addendum remains: no tools, whole-line header form preferred,
short replies, fences plus at most a couple of commentary lines.

---

## 11. Backend cache notes (non-normative)

Cache placement is backend-specific and is not part of the edit semantics.

- **FastFlowLM**: the boundary prefix slot covers the `system` content before
  the first user turn. A review-mode buffer must therefore be in `system` to be
  cached; an edit-turn buffer in `user` is re-prefilled. Croft does not manage
  the engine's slots; it only keeps the snapshot stable when it wants a hit.
- **Anthropic**: use `cache_control` on the document block. The fence protocol
  is unchanged.
- **OpenAI-compatible servers**: automatic prefix caching usually applies to
  any stable prefix; the file's exact message position is less important.
- Do not put FastFlowLM slot sizes or per-token cache costs into this protocol;
  they are backend facts, not protocol semantics.

---

## 12. Versioning

- This is protocol version **1.0**.
- The prompt and the editor ship together. There is no runtime
  `coordinate_space` switch and no dual interpretation in one turn.
- A version string MAY be logged and asserted by tests; it MUST NOT change the
  semantics at runtime.
- A semantic change requires a new protocol version, a new prompt, and an
  editor release. Old and new clients do not share a turn.

---

## 13. Tests

The editor SHOULD have:

### Unit

- `C_R`/`C_L` mapping with replacements and insertions.
- insertion at the same position: second after first.
- replacement at a boundary after/before an earlier insertion.
- overlap rejection for non-zero/non-zero, zero-width inside, and boundaries.
- whole-line range conversion, including the last line and no trailing newline.
- character range conversion, including `START == END`.
- multiple files with independent snapshots.
- Unicode code points and CRLF normalisation.
- path validation.
- note row mapping and stale notes.

### Property-based

Generate random snapshots, random model fences in snapshot coordinates, and
random user edits in current-buffer coordinates. Compare the editor's final
buffer and error set with a reference implementation that:

1. applies model fences to `S_f` in order, rejecting overlaps;
2. applies user edits to `C_f` at the same event points;
3. marks stale ranges when a user edit touches model-inserted text.

A rejected fence must leave the mapping for later fences unchanged.

### Streaming

- body streamed token by token;
- user edit before/inside/after the target;
- rollback of a partial body;
- cancellation mid-fence;
- `<<<END>>>` sealing.

### Prompt

- the old "later fences account..." sentence is absent;
- snapshot semantics is present;
- review-mode wording is absent until approved.

---

## 14. Examples

### 14.1 Replace one whole line (preferred)

```text
<<<EDIT greet.py:1-1>>>
def greet(name: str) -> str:
<<<END>>>
```

`START_ROW = END_ROW = 1`; the body replaces line 1 (gutter line 2) including
its line terminator.

### 14.2 Replace a character range

Replace columns 15..19 of row 0 (gutter line 1):

```text
<<<EDIT demo.txt:0:15-0:19>>>
new
<<<END>>>
```

### 14.3 Insert without deleting

```text
<<<EDIT demo.txt:0:5-0:5>>>
inserted
<<<END>>>
```

### 14.4 Note

```text
<<<NOTE word-switcher.cpp:486>>>
This is the plugin declaration; no edit needed.
<<<END>>>
```

### 14.5 Overlap rejected

Model has already applied a replacement at snapshot `[10, 20)`. A later fence
with range `[15, 18)` is rejected as `overlap`; it is not applied, its body is
ignored, and the editor records a history note for the next turn.

### 14.6 Same-position insertions

Two insertions at snapshot `p`:

- first inserts `"A"`;
- second inserts `"B"`.

The current buffer has `"AB"` at that point: the second insertion followed the
first. A replacement starting exactly at `p` later starts after `"AB"` and
does not consume it.

---

## 15. Non-goals

- Snapshot + delta across turns.
- Model-side shifting of later fences.
- Review mode until the maintainer approves it.
- Backend-specific cache management from croft.
- Applying a fence partially or "best effort" on an invalid range.
