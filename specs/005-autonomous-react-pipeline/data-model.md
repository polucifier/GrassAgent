# Phase 1 Data Model: Autonomous ReAct Tool-Query Pipeline Mode

**Date**: 2026-11-30 | **Plan**: [plan.md](./plan.md) | **Spec**: [spec.md](./spec.md) | **Research**: [research.md](./research.md)

This document defines the persisted and in-memory entities added or extended by Feature 005 (`--pipeline autonomous`), the per-attempt trace artifact schema (`attempt_N.trace.json`), pipeline state machines, and validation invariants. It is the authoritative shape reference for `grass_agent/autonomous.py`, `llm_provider.py`, `code_generator.py`, `grass_agent/healing.py`, `grass_agent/config.py`, `grass_agent/results.py`, `grass_agent/reporting.py`, and [contracts/](./contracts/).

Existing Gate 2, Gate 3, and Feature 004 entities (`Attempt`, `CaseResult`, `ResumeKey`, `RunSummary`, `RepairContext`, `RepairTurn`, `PipelineGenerationResult`) are extended additively with backward-compatible defaults. No existing field is renamed or removed, and `case_result.json` stays at `schema_version: 1`.

---

## 1. Entity: ToolCallRecord

Represents one read-only tool invocation requested by the model during the pre-synthesis ReAct loop.

| Field | Type | Required | Notes |
|---|---|---|---|
| `turn` | int | yes | 1-based ReAct turn index in which the call was requested |
| `tool` | string | yes | Requested tool name (e.g., `search_modules`, `get_manual_card`, `describe_vector`, `describe_raster`) |
| `args` | dict | yes | Normalized arguments dictionary |
| `canonical_key` | string | yes | Deterministic identity key: `f"{tool}:{json.dumps(args, sort_keys=True)}"` |
| `status` | string | yes | `"ok"` \| `"duplicate"` \| `"not_found"` \| `"invalid_args"` \| `"unknown_tool"` \| `"budget_exceeded"` \| `"timeout"` \| `"error"` |
| `observation` | string | yes | Compact structured text returned to the model for this call |
| `tokens` | int | yes | Conservative token estimate (`estimate_tokens(observation)`) |
| `cached` | bool | no | `True` when served from the per-run layer metadata cache |

**Summary projection stored in `Attempt.tool_calls`**:
To keep `case_result.json` compact while full observations live in `attempt_N.trace.json`, each entry in `Attempt.tool_calls` stores:
```json
{
  "turn": 1,
  "tool": "describe_raster",
  "args": {"map_name": "elevation"},
  "status": "ok",
  "tokens": 68
}
```

---

## 2. Entity: VectorLayerMetadata

Read-only topology and attribute column summary produced by `describe_vector(map_name)`.

| Field | Type | Required | Notes |
|---|---|---|---|
| `map_name` | string | yes | Canonical dataset vector name (without `@PERMANENT`) |
| `mapset` | string | yes | `"PERMANENT"` |
| `found` | bool | yes | `True` if present in `inventory.vectors` and inspected; `False` otherwise |
| `points` | int | no | Count from `v.info -t` (`0` if not found) |
| `lines` | int | no | Count from `v.info -t` |
| `boundaries` | int | no | Count from `v.info -t` |
| `centroids` | int | no | Count from `v.info -t` |
| `areas` | int | no | Count from `v.info -t` |
| `islands` | int | no | Count from `v.info -t` |
| `primitives` | int | no | Total primitives count from `v.info -t` |
| `is_3d` | bool | no | `map3d` flag from `v.info -t` |
| `columns` | list of dict | yes | Ordered list of `{"name": str, "sql_type": str}` from `v.info -c`; `[]` if no attribute table is attached |
| `error` | string \| null | no | Structured diagnostic when `found=False` or subprocess timed out |

**Rendered observation format**:
```text
Vector Map: roads@PERMANENT
Topology: primitives=825, points=0, lines=825, boundaries=0, centroids=0, areas=0, islands=0, is_3d=False
Attribute Columns (5): cat (INTEGER), MAJORRDS_ (INTEGER), ROAD_NAME (CHARACTER), MULTILANE (CHARACTER),PROPOSED (CHARACTER)
```

---

## 3. Entity: RasterLayerMetadata

Read-only storage type, spatial resolution, and range summary produced by `describe_raster(map_name)`.

| Field | Type | Required | Notes |
|---|---|---|---|
| `map_name` | string | yes | Canonical dataset raster name (without `@PERMANENT`) |
| `mapset` | string | yes | `"PERMANENT"` |
| `found` | bool | yes | `True` if present in `inventory.rasters` and inspected; `False` otherwise |
| `datatype` | string | no | `"CELL"` \| `"FCELL"` \| `"DCELL"` (from `r.info -g`) |
| `north` | string \| float | no | Northern boundary from `r.info -g` |
| `south` | string \| float | no | Southern boundary from `r.info -g` |
| `east` | string \| float | no | Eastern boundary from `r.info -g` |
| `west` | string \| float | no | Western boundary from `r.info -g` |
| `nsres` | string \| float | no | North-south resolution from `r.info -g` |
| `ewres` | string \| float | no | East-west resolution from `r.info -g` |
| `rows` | int | no | Row count from `r.info -g` |
| `cols` | int | no | Column count from `r.info -g` |
| `min_val` | float \| int \| null | no | Minimum value from `r.info -r` |
| `max_val` | float \| int \| null | no | Maximum value from `r.info -r` |
| `error` | string \| null | no | Structured diagnostic when `found=False` or subprocess timed out |

**Rendered observation format**:
```text
Raster Map: elevation@PERMANENT
Storage Type: FCELL (floating-point; note: integer-only tools like r.reclass require CELL input or r.recode/r.mapcalc)
Region & Resolution: rows=1350, cols=1500, nsres=10, ewres=10 (north=228500, south=215000, east=645000, west=630000)
Value Range: min=55.57879, max=156.3299
```

---

## 4. Entity: ReActTrace (`attempt_N.trace.json`)

Full per-attempt autonomous reasoning trace persisted to `benchmarks/output_execution/<case_id>/attempt_<N>.trace.json`.

| Field | Type | Required | Notes |
|---|---|---|---|
| `pipeline` | string | yes | `"autonomous"` |
| `max_tool_calls` | int | yes | Configured ceiling for this run (default `6`) |
| `react_turns` | int | yes | Total LLM turns executed in the ReAct loop (`>= 1`) |
| `tool_call_count` | int | yes | Total tool calls processed (`<= max_tool_calls`) |
| `duplicate_tool_calls` | int | yes | Number of duplicate calls intercepted and rejected |
| `inspected_maps` | list of string | yes | Deduplicated ordered list of valid dataset maps inspected (e.g., `["elevation", "roads"]`) |
| `retrieved_tools` | list of string | yes | Deduplicated ordered list of modules fetched via `get_manual_card` |
| `manual_tokens` | int | yes | Cumulative token estimate of rendered manual cards |
| `manual_omissions` | list of string | yes | Optional prose omissions from rendered manual cards |
| `react_prompt_tokens` | int | yes | Cumulative prompt tokens across pre-synthesis tool-calling turns |
| `react_completion_tokens` | int | yes | Cumulative completion tokens across pre-synthesis tool-calling turns |
| `synthesis_prompt_tokens` | int | yes | Final code-emitting turn prompt tokens (`Attempt.prompt_tokens`) |
| `synthesis_completion_tokens` | int | yes | Final code-emitting turn completion tokens (`Attempt.completion_tokens`) |
| `autonomous_fallback` | bool | yes | `True` when the loop fell back to `manual-kb` single-shot synthesis |
| `fallback_reason` | string \| null | no | Explanation when `autonomous_fallback=True` (e.g., `"max_tool_calls_exhausted_without_code"`) |
| `tool_calls` | list of ToolCallRecord | yes | Full ordered tool call records including observations |

---

## 5. Entity: PipelineMode (extended)

| Value | Meaning |
|---|---|
| `legacy` | Existing top-k retrieval + `format_context()` + single-shot synthesis; default |
| `manual-kb` | Top-k retrieval + budgeted `ManualCard`s + single-shot synthesis |
| `planned` | Candidate shortlist + validated JSON plan + per-step `ManualCard`s + synthesis |
| **`autonomous`** | Zero-upfront-card ReAct loop (`search_modules`, `get_manual_card`, `describe_vector`, `describe_raster`) + synthesis, with deterministic `manual-kb` fallback and single-shot `Healer` repair |

---

## 6. Entity: PipelineGenerationResult (extended)

Additive fields appended to `PipelineGenerationResult` in `code_generator.py` (all defaulted):

| Field | Type | Default | Notes |
|---|---|---|---|
| **`react_turns`** | int | `0` | Number of LLM turns in the ReAct loop |
| **`tool_calls`** | list of dict | `[]` | Compact tool-call summaries for `Attempt.tool_calls` |
| **`tool_call_count`** | int | `0` | `len(tool_calls)` |
| **`duplicate_tool_calls`** | int | `0` | Rejected duplicate calls within the attempt |
| **`inspected_maps`** | list of string | `[]` | Dataset layers inspected via `describe_vector`/`describe_raster` |
| **`layer_metadata_block`** | string | `""` | Formatted summary of inspected layer metadata passed to `Healer` on Attempt 2+ |
| **`autonomous_fallback`** | bool | `False` | `True` if ReAct loop fell back to `manual-kb` |
| **`fallback_reason`** | string | `""` | Diagnostic reason for fallback |
| **`react_prompt_tokens`** | int | `0` | Cumulative pre-synthesis tool-turn prompt tokens |
| **`react_completion_tokens`** | int | `0` | Cumulative pre-synthesis tool-turn completion tokens |
| **`react_trace`** | dict \| null | `None` | Full payload persisted to `attempt_N.trace.json` |

---

## 7. Entity: Attempt (extended)

Additive fields appended to `Attempt` in `grass_agent/results.py` after the Feature 004 fields (all defaulted so positional construction and legacy/Feature 004 JSON deserialization work unchanged):

| Field | Type | Default | Notes |
|---|---|---|---|
| **`react_turns`** | int | `0` | LLM turns executed in the ReAct loop (`0` outside `autonomous` or on repair turns) |
| **`tool_calls`** | list of dict | `[]` | Ordered list of `{"turn": int, "tool": str, "args": dict, "status": str, "tokens": int}` |
| **`tool_call_count`** | int | `0` | Must equal `len(tool_calls)` and `<= max_tool_calls` |
| **`duplicate_tool_calls`** | int | `0` | Count of duplicate tool calls rejected in-loop |
| **`inspected_maps`** | list of string | `[]` | Dataset map names inspected during the attempt |
| **`autonomous_fallback`** | bool | `False` | `True` when ReAct fell back to `manual-kb` without charging a tier |
| **`react_prompt_tokens`** | int | `0` | Cumulative prompt tokens of pre-synthesis tool-calling turns |
| **`react_completion_tokens`** | int | `0` | Cumulative completion tokens of pre-synthesis tool-calling turns |

**Token accounting rule (Clarification Q3)**:
- `Attempt.prompt_tokens` and `Attempt.completion_tokens` store the final code-emitting synthesis turn's token counts, so `attempt.prompt_tokens <= num_ctx` accurately verifies single-window fit.
- `Attempt.react_prompt_tokens` and `Attempt.react_completion_tokens` store the cumulative tokens of all pre-synthesis tool-calling turns.

---

## 8. Entity: ResumeKey (extended)

Additive field appended to `ResumeKey` in `grass_agent/results.py`:

| Field | Type | Default | Notes |
|---|---|---|---|
| **`max_tool_calls`** | int | `6` | Per-attempt ReAct tool-call ceiling; compared in `matches()` when `pipeline == "autonomous"` |

**Rules**:
- `ResumeKey.matches(other)` requires `self.pipeline == other.pipeline`, `self.num_ctx == other.num_ctx`, `self.effective_manual_budget == other.effective_manual_budget`, and when `self.pipeline == "autonomous"`, `self.max_tool_calls == other.max_tool_calls`.
- Persisted keys from Gate 2, Gate 3, and Feature 004 load with `max_tool_calls = 6` and continue to match identically under `legacy`, `manual-kb`, and `planned`.

---

## 9. Entity: RunSummary (extended)

Additive fields appended to `RunSummary` in `grass_agent/reporting.py`:

| Field | Type | Default | Notes |
|---|---|---|---|
| **`max_tool_calls`** | int | `6` | Configured per-attempt tool-call ceiling |
| **`react_turns_total`** | int | `0` | Sum of `attempt.react_turns` across all attempts in the run |
| **`tool_calls_total`** | int | `0` | Sum of `attempt.tool_call_count` across all attempts in the run |
| **`duplicate_tool_calls`** | int | `0` | Sum of `attempt.duplicate_tool_calls` across all attempts in the run |
| **`layer_inspections`** | int | `0` | Total `describe_vector` and `describe_raster` calls across the run |
| **`autonomous_fallbacks`** | int | `0` | Count of attempts where `attempt.autonomous_fallback` is `True` |

---

## 10. Entity: RepairContext (extended)

Additive field appended to `RepairContext` in `grass_agent/healing.py`:

| Field | Type | Default | Notes |
|---|---|---|---|
| **`layer_metadata`** | string | `""` | Rendered `describe_vector` / `describe_raster` observations gathered during Attempt 1 |

**Rendering rule**:
- When `self.layer_metadata.strip()` is non-empty, `RepairContext._feature_block()` includes:
  ```markdown
  ### Inspected Layer Metadata (authoritative)

  <layer_metadata>
  ```
- When `self.layer_metadata` is empty (all `legacy`, `manual-kb`, and `planned` runs, or `autonomous` runs that did not inspect layers), `RepairContext.to_user_message()` is byte-for-byte unchanged.

---

## 11. Artifact Layout

```text
benchmarks/output_execution/<case_id>/
├── case_result.json
├── attempt_1.py
├── attempt_1.log
├── attempt_1.stdout
├── attempt_1.stderr
├── attempt_1.maps.json          # when executed
├── attempt_1.semantic.json      # when probed
├── attempt_1.plan.json          # planned mode only
├── attempt_1.manuals.json       # manual-kb, planned, and autonomous (when cards rendered)
├── attempt_1.trace.json         # NEW (autonomous mode): ReActTrace with full tool calls & observations
└── final.py
```

---

## 12. State Machines

### 12.1 Autonomous Attempt-1 ReAct Loop (`grass_agent/autonomous.py`)

```text
Start Attempt 1 (pipeline = autonomous)
  │
  ├─ Build initial messages:
  │    system = AUTONOMOUS_SYSTEM_PROMPT
  │    user   = Task + Available Dataset Maps (ZERO pre-injected manual cards)
  │    tools  = [search_modules, get_manual_card, describe_vector, describe_raster]
  │
  ▼
Turn Loop (while tool_call_count < max_tool_calls):
  │
  ├─ Call provider.chat_with_tools(messages, tools=TOOL_SCHEMAS)
  │    ├─ Native tool_calls present? -> extract calls
  │    ├─ Else structured JSON tool call in content (and no Python script)? -> parse calls
  │    └─ Else content contains Python code?
  │         └─ Extract & normalize Python code -> RETURN PipelineGenerationResult (autonomous_fallback=False)
  │
  ├─ For each requested tool call (stopping if tool_call_count reaches max_tool_calls):
  │    ├─ Compute canonical_key = (tool_name, canonical_json_args)
  │    ├─ Is canonical_key already in seen_calls?
  │    │    ├─ YES -> record status="duplicate", increment duplicate_tool_calls,
  │    │    │         return duplicate notice without re-executing tool.
  │    │    │         If 2 consecutive duplicates -> break to Final Synthesis Turn.
  │    │    └─ NO  -> execute read-only tool (search_modules / get_manual_card / describe_vector / describe_raster),
  │    │              enforce 45% manual budget & 15s layer-inspection timeout,
  │    │              record ToolCallRecord, append observation message.
  │    └─ If cumulative context approaches num_ctx ceiling -> break to Final Synthesis Turn.
  │
  ▼
Final Synthesis Turn (when ceiling/duplicate/budget reached without code):
  │
  ├─ Append synthesis instruction message ("Tool budget reached. Emit ONLY the executable grass.tools Python script now.")
  ├─ Call provider.chat_with_stats(messages, tools=None)
  ├─ Extract & normalize Python code:
  │    ├─ Non-empty valid syntax? -> RETURN PipelineGenerationResult (autonomous_fallback=False)
  │    └─ Empty or unparseable / provider error?
  │         └─ Clean Fallback to manual-kb synthesis (seeding gathered ManualCards + layer_metadata_block),
  │            mark autonomous_fallback=True (zero repair tier charged) -> RETURN PipelineGenerationResult
```

### 12.2 Attempt 2+ Repair Flow in Autonomous Mode

```text
Attempt 1 fails static_guard() or executor.execute()
  │
  ├─ Charge static or runtime tier (existing Gate 3 budget rules)
  ├─ Do NOT re-enter multi-turn ReAct loop (Clarification Q2)
  ├─ Build RepairContext via Healer.build_context():
  │    - Preserve Attempt 1 layer_metadata_block (describe_vector / describe_raster findings)
  │    - Escalate deterministically across attempts:
  │        Rung 1: Same-tool ManualCard + exact error excerpt + legal range
  │        Rung 2: Parameter/option pivot table (flags + closed enums)
  │        Rung 3: Tool swap from TOOL_FAMILIES
  └─ Run Healer.repair() -> SHA-256 byte/AST no-op check -> static_guard(strict_options=True) -> Executor
```

---

## 13. Invariants

| # | Invariant | Spec Ref |
|---|---|---|
| I1 | `legacy`, `manual-kb`, and `planned` behavior and all 515 existing tests remain unchanged | FR-002, SC-007 |
| I2 | `autonomous` Attempt 1 starts with zero pre-injected manual cards; cards load only via `get_manual_card` or on `manual-kb` fallback | FR-007 |
| I3 | Only the 4 allowlisted read-only tools (`search_modules`, `get_manual_card`, `describe_vector`, `describe_raster`) can be dispatched | FR-007 |
| I4 | `describe_vector` and `describe_raster` reject map names absent from `MapInventory` without launching GRASS and never mutate `PERMANENT` | FR-010, FR-011, FR-012 |
| I5 | Every `autonomous` attempt enforces `0 <= tool_call_count == len(tool_calls) <= max_tool_calls` (default `6`, range `1..12`) | FR-004, FR-014, FR-022 |
| I6 | Duplicate `(tool_name, canonical_json_args)` calls within an attempt are rejected without re-execution and increment `duplicate_tool_calls` | FR-015, SC-004 |
| I7 | Cumulative rendered `ManualCard` tokens in an attempt never exceed `manual_context_tokens` (45% of `num_ctx`), and mandatory card sections (signature, flags, closed enums) are never silently truncated | FR-016, SC-005 |
| I8 | Pre-synthesis `autonomous_fallback` to `manual-kb` consumes zero static or runtime repair tiers; maximum candidates per case remain `1 + static_limit + runtime_limit` | FR-017, FR-019 |
| I9 | Attempt 2+ repairs in `autonomous` mode use the single-shot `Healer` escalation ladder enriched with Attempt 1's `layer_metadata` and `ManualCard`s without re-entering ReAct | FR-019 |
| I10 | `Attempt.prompt_tokens` / `completion_tokens` record the final synthesis turn (measuring single-window fit against `num_ctx`); `react_prompt_tokens` / `react_completion_tokens` record cumulative pre-synthesis tool turns | FR-020 |
| I11 | `ResumeKey.matches()` isolates `pipeline == "autonomous"` and `max_tool_calls` while keeping Gate 2/3 and Feature 004 keys backward-compatible | FR-023, SC-008 |
| I12 | In `legacy`, `manual-kb`, and `planned` modes, `react_turns == 0`, `tool_call_count == 0`, `tool_calls == []`, and `autonomous_fallback is False`; in `autonomous` mode, `planned_tools == []` | FR-022 |
