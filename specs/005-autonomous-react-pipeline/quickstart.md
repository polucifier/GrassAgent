# Quickstart: Autonomous ReAct Tool-Query Pipeline Mode (`--pipeline autonomous`)

**Date**: 2026-11-30 | **Plan**: [plan.md](./plan.md) | **Spec**: [spec.md](./spec.md)

Runnable validation scenarios for Feature 005 (`--pipeline autonomous`). Commands assume the repository root and `.venv/bin/python`.

## Prerequisites

- Linux host with local GRASS 8.5.0 (`/usr/bin/grass`) and the schema-v2 knowledge base (`data/grass_knowledge.db`).
- Provisioned North Carolina dataset (`nc_basic_spm_grass8` or `nc_spm_08_grass7`) with read-only `PERMANENT`.
- Local Ollama service with `qwen2.5-coder:7b`, `qwen2.5-coder:14b`, `qwen2.5-coder:32b` (`:3b` optional for smoke checks), and `nomic-embed-text`.
- `.venv` with project dependencies and all 515 pre-existing tests passing.
- Zero network connectivity required.

```sh
cd /home/rhea/Downloads/grass-agent-opencode
.venv/bin/python -m pytest --collect-only -q
# Expected: 515 tests collected before Feature 005 additions
```

---

## Scenario 1 — Governance Amendment (`v1.4.0` → `v1.5.0`)

```sh
grep -n "Version\|005-autonomous-react-pipeline\|autonomous" .specify/memory/constitution.md
```

Expected:
- Version is `1.5.0`, dated on or after `2026-11-30`.
- `005-autonomous-react-pipeline` (Step C) is named as the current milestone.
- Bounded, read-only pre-synthesis KB and dataset layer inspection tool calls in `--pipeline autonomous` are authorized while preserving the zero-chat executable-Python final-output contract, offline mandate, and `PERMANENT` immutability.

---

## Scenario 2 — Read-Only Knowledge Base & Layer Inspection Tools

```sh
.venv/bin/python -m pytest tests/test_autonomous_tools.py -q
```

Expected:
- `search_modules(query, limit=8)` delegates directly to `GrassToolsRetriever.retrieve()` and clamps `limit` to `1..12`.
- `get_manual_card(module_name)` normalizes dotted/underscore names (`r_recode` → `r.recode`), delegates to `render_manual_cards()` within the 45% documentation budget, and returns closest candidate names on unknown modules.
- `describe_vector(map_name)` and `describe_raster(map_name)` reject non-existent maps against `MapInventory` without launching GRASS, strip `@PERMANENT`, enforce the 15s timeout, cache per `(dataset_path, map_type, map_name)`, and return topology/columns (`v.info -t`/`-c`) and storage type/resolution/range (`r.info -g`/`-r`) without modifying `PERMANENT`.

---

## Scenario 3 — Bounded ReAct Loop Guardrails, Duplicate Rejection, and Fallback

```sh
.venv/bin/python -m pytest tests/test_autonomous_react.py -q
```

Expected:
- Attempt 1 starts with zero pre-injected manual cards (`FR-007`).
- Native Ollama `tool_calls` and the structured-text JSON tool-call fallback parser both dispatch allowlisted tools cleanly.
- Tool calls per attempt never exceed `--max-tool-calls` (default `6`, bounded `1..12`; values outside `1..12` exit `2`).
- Identical `(tool_name, canonical_json_args)` calls within the same attempt are rejected without re-executing the tool and increment `duplicate_tool_calls`; two consecutive duplicates force immediate code synthesis.
- Exhausted or stalled loops fall back cleanly to `manual-kb` synthesis (reusing gathered `ManualCard`s and layer metadata), set `autonomous_fallback=True`, and charge zero static or runtime repair tiers.
- Turn-1 direct Python code emission succeeds with `react_turns=1`, `tool_call_count=0`, `autonomous_fallback=False`.

---

## Scenario 4 — Single-Shot `Healer` Integration, Telemetry, and Four-Mode Ablation

```sh
.venv/bin/python -m pytest tests/test_autonomous_healing_reporting.py -q
```

Expected:
- When Attempt 1 fails static validation or runtime execution in `autonomous` mode, Attempt 2+ uses the deterministic single-shot `Healer` escalation ladder (same-tool card → parameter pivot → tool swap) enriched with Attempt 1's `layer_metadata` and `ManualCard`s without re-entering ReAct.
- `Attempt.prompt_tokens` / `completion_tokens` record the final synthesis turn while `react_prompt_tokens` / `react_completion_tokens` record cumulative pre-synthesis tool turns.
- `attempt_1.trace.json` is written atomically and `check_invariants()` validates `autonomous` records while keeping all Gate 2, Gate 3, and Feature 004 artifacts valid.
- `ResumeKey.matches()` isolates `pipeline="autonomous"` and `max_tool_calls`.
- `render_gate3_markdown()` and `render_pipeline_ablation()` render four-mode ablation tables (`legacy`, `manual-kb`, `planned`, `autonomous`).

---

## Scenario 5 — Zero-Regression Full Test Suite

```sh
.venv/bin/python -m pytest -q
```

Expected:
- All 515 pre-existing tests plus all new Feature 005 unit and integration tests pass with zero regressions and zero outbound network calls.

---

## Scenario 6 — End-to-End `--pipeline autonomous` Pilot Run

```sh
.venv/bin/python -m benchmarks.run_gate3 --clean \
  --pipeline autonomous \
  --model qwen2.5-coder:32b \
  --num-ctx 8192 \
  --max-tool-calls 6 \
  -k pilot_tc_08,pilot_tc_14,pilot_tc_32 \
  --report-path benchmarks/pilot_autonomous_report.md
```

Expected:
- On `pilot_tc_32`, the model can inspect `elevation` / slope raster type (`FCELL`/`DCELL`) and `r.reclass` / `r.recode` manual cards on demand, pivoting to `r.recode`, `r.mapcalc`, or file/stream rules.
- `attempt_1.trace.json` and `case_result.json` record the tool calls, inspected maps, token counts, and turn counts.
- `PERMANENT` mapset hash is unchanged (`permanent_hash_before == permanent_hash_after`), zero scratch directories are leaked, and zero duplicate candidates execute.

---

## Scenario 7 — Four-Mode Ablation Report (`--report-only --ablation-dirs`)

```sh
.venv/bin/python -m benchmarks.run_gate3 --report-only \
  --ablation-dirs benchmarks/output_legacy,benchmarks/output_manual_kb,benchmarks/output_planned,benchmarks/output_autonomous \
  --report-path benchmarks/gate3_four_mode_ablation.md
```

Expected:
- Renders a combined Gate 3 report comparing `legacy`, `manual-kb`, `planned`, and `autonomous` rows with separate denominators and without invoking Ollama, GRASS, or network sockets.
