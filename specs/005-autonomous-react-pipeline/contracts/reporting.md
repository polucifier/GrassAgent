# Contract: Results, Trace Persistence, Invariants, and Four-Mode Ablation (`grass_agent/results.py`, `grass_agent/reporting.py`)

**Date**: 2026-11-30 | **Plan**: [../plan.md](../plan.md) | **Data model**: [../data-model.md](../data-model.md)

Normative contract for persisting Feature 005 autonomous telemetry in `case_result.json` and `attempt_N.trace.json`, enforcing invariants in `check_invariants()`, isolating resumes in `ResumeKey`, and rendering four-mode Gate 3 ablation tables. `case_result.json` stays at `schema_version: 1`.

## 1. `Attempt` Additive Fields (`grass_agent/results.py`)

Appended after `planner_completion_tokens` with defaults so existing positional callers and persisted JSON files load unchanged:

| Field | Type | Default | Invariant Rule |
|---|---|---|---|
| `react_turns` | int | `0` | `>= 0`; must be `0` when `pipeline != "autonomous"` |
| `tool_calls` | list of dict | `[]` | Each entry has `turn`, `tool`, `args`, `status`, `tokens`; `[]` when `pipeline != "autonomous"` |
| `tool_call_count` | int | `0` | Must equal `len(tool_calls)` and `<= max_tool_calls`; every recorded request, including `status="duplicate"`, increments this counter and consumes the ceiling |
| `duplicate_tool_calls` | int | `0` | Must equal `sum(1 for c in tool_calls if c.get("status") == "duplicate")` |
| `inspected_maps` | list of string | `[]` | Deduplicated dataset map names inspected via `describe_vector`/`describe_raster` |
| `autonomous_fallback` | bool | `False` | `False` when `pipeline != "autonomous"` |
| `react_prompt_tokens` | int | `0` | Cumulative pre-synthesis tool-turn prompt tokens (`0` outside `autonomous`) |
| `react_completion_tokens` | int | `0` | Cumulative pre-synthesis tool-turn completion tokens (`0` outside `autonomous`) |

### Token Accounting Invariant (Clarification Q3)
- `attempt.prompt_tokens` and `attempt.completion_tokens` store the final code-emitting synthesis turn's token counts.
- `reporting.py` continues to check `attempt.prompt_tokens > summary.num_ctx` for single-window `context_overflow_events` without false positives from multi-turn summation.

---

## 2. Companion Trace Artifact (`attempt_N.trace.json`)

In `autonomous` mode, `run_case()` writes `attempt_<ordinal>.trace.json` atomically via `save_trace_artifact(output_root, tc_id, ordinal, payload)` in `grass_agent/results.py`:

```json
{
  "pipeline": "autonomous",
  "max_tool_calls": 6,
  "react_turns": 3,
  "tool_call_count": 3,
  "duplicate_tool_calls": 0,
  "inspected_maps": ["elevation"],
  "retrieved_tools": ["r.slope.aspect", "r.recode", "r.to.vect"],
  "manual_tokens": 1180,
  "manual_omissions": ["r.slope.aspect: DESCRIPTION", "r.recode: DESCRIPTION"],
  "react_prompt_tokens": 2410,
  "react_completion_tokens": 145,
  "synthesis_prompt_tokens": 1620,
  "synthesis_completion_tokens": 112,
  "autonomous_fallback": false,
  "fallback_reason": "",
  "tool_calls": [
    {
      "turn": 1,
      "tool": "describe_raster",
      "args": {"map_name": "elevation"},
      "canonical_key": "describe_raster:{\"map_name\": \"elevation\"}",
      "status": "ok",
      "observation": "Raster Map: elevation@PERMANENT\nStorage Type: FCELL ...",
      "tokens": 68,
      "cached": false
    }
  ]
}
```

---

## 3. `ResumeKey` Additions (`grass_agent/results.py`)

| Field | Type | Default | Matching Rule |
|---|---|---|---|
| `max_tool_calls` | int | `6` | Checked in `ResumeKey.matches(other)` when `self.pipeline == "autonomous"` |

- Any mismatch in `pipeline` (`legacy`, `manual-kb`, `planned`, `autonomous`), `num_ctx`, `effective_manual_budget`, or (for `autonomous`) `max_tool_calls` causes `is_reusable()` to reject the persisted result and re-run from Attempt 1.
- Legacy, `manual-kb`, and `planned` results omit `max_tool_calls` in older JSON files; `ResumeKey(**key)` defaults `max_tool_calls = 6` and ignores it when `pipeline != "autonomous"`.

---

## 4. Pipeline Invariants in `check_invariants()` (`grass_agent/results.py`)

`_check_pipeline_invariants(result)` is extended with:
1. **Valid Pipeline Mode (`P7`)**:
   `run_pipeline` must be in `("legacy", "manual-kb", "planned", "autonomous")`. Every attempt's `pipeline`, `num_ctx`, and resolved manual budget must match the run.
2. **Cross-Mode Isolation (`P11` / `P12`)**:
   - If `run_pipeline in ("legacy", "manual-kb", "autonomous")`: `attempt.planned_tools` must be empty (`[]`), `attempt.planner_invocations == 0`, `attempt.plan_repair_count == 0`, and `attempt.replan_count == 0`.
   - If `run_pipeline in ("legacy", "manual-kb", "planned")`: `attempt.react_turns == 0`, `attempt.tool_call_count == 0`, `attempt.tool_calls == []`, `attempt.duplicate_tool_calls == 0`, and `attempt.autonomous_fallback is False`.
3. **Autonomous Bounds (`P12`)**:
   - In `autonomous` mode:
     - `attempt.tool_call_count == len(attempt.tool_calls)`, where rejected duplicate requests are recorded in `tool_calls` and counted exactly like executed requests
     - `0 <= attempt.tool_call_count <= max_tool_calls` (resolved from `result.resume_key.max_tool_calls` or default `6`), so duplicates cannot extend the loop
     - `attempt.duplicate_tool_calls == sum(1 for c in attempt.tool_calls if isinstance(c, dict) and c.get("status") == "duplicate")`
     - `0 <= attempt.react_turns <= max_tool_calls + 2`; `attempt.react_turns == 0` on repair attempts

---

## 5. `RunSummary` and Gate 3 Report (`grass_agent/reporting.py`)

### `RunSummary` Additive Aggregates
- `max_tool_calls: int = 6`
- `react_turns_total: int = 0`
- `tool_calls_total: int = 0`
- `duplicate_tool_calls: int = 0`
- `layer_inspections: int = 0`
- `autonomous_fallbacks: int = 0`

### Gate 3 `Pipeline diagnostics` Section
Adds rows for:
- `ReAct turns`: `summary.react_turns_total`
- `Tool calls`: `summary.tool_calls_total`
- `Duplicate tool calls`: `summary.duplicate_tool_calls`
- `Layer inspections`: `summary.layer_inspections`
- `Autonomous fallbacks`: `summary.autonomous_fallbacks`

### Gate 3 Four-Mode `Pipeline ablation` Table (`render_pipeline_ablation`)
`ablation_row(summary)` and `render_pipeline_ablation(rows)` include autonomous telemetry alongside planner telemetry so all four modes (`legacy`, `manual-kb`, `planned`, `autonomous`) can be compared in a single table:

```markdown
| Pipeline | Cases | Pass@Executed | Pass@Semantic | Plan repairs | Plan fallbacks | Replans | Shortfalls | Tool calls | Layer inspections | Auto fallbacks | Tool swaps | P95 latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
```

Existing callers passing rows without `tool_calls_total`, `layer_inspections`, or `autonomous_fallbacks` default those columns to `0` so all existing Feature 004 ablation tests remain compatible.
