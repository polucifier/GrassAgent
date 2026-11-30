# Contract: Feature 005 CLI and Configuration (`benchmarks/run_gate2.py`, `benchmarks/run_gate3.py`, `config.py`, `grass_agent/config.py`)

**Date**: 2026-11-30 | **Plan**: [../plan.md](../plan.md) | **Data model**: [../data-model.md](../data-model.md)

Normative command-line and configuration contract for adding `--pipeline autonomous` alongside `legacy`, `manual-kb`, and `planned`.

## 1. Harness Invocation

```sh
# Default: legacy mode (unchanged)
.venv/bin/python -m benchmarks.run_gate3 --pipeline legacy

# Feature 004 Step A: manual-kb
.venv/bin/python -m benchmarks.run_gate3 --pipeline manual-kb

# Feature 004 Step B: planned
.venv/bin/python -m benchmarks.run_gate3 --pipeline planned

# Feature 005 Step C: autonomous ReAct tool-query mode
.venv/bin/python -m benchmarks.run_gate3 --pipeline autonomous

# Custom ReAct tool-call budget and 16K context
.venv/bin/python -m benchmarks.run_gate3 \
  --pipeline autonomous \
  --model qwen2.5-coder:32b \
  --num-ctx 16384 \
  --max-tool-calls 6

# Gate 2 shares the same pipeline selector
.venv/bin/python -m benchmarks.run_gate2 --pipeline autonomous
```

## 2. Shared CLI Options and Environment Variables

| Flag | Env Var | Type | Default | Meaning |
|---|---|---|---|---|
| `--pipeline` | `GRASS_PIPELINE` | enum | `legacy` | `legacy` \| `manual-kb` \| `planned` \| `autonomous` |
| `--max-tool-calls` | `GRASS_MAX_TOOL_CALLS` | int | `6` | Maximum read-only tool calls per `autonomous` attempt (`1..12`) |
| `--num-ctx` | `GRASS_NUM_CTX` | int | `8192` | Model context window used for budget calculation (`8192` or `16384`) |
| `--manual-context-tokens` | `GRASS_MANUAL_CONTEXT_TOKENS` | int | `int(0.45 * num_ctx)` | Explicit documentation token budget (`<= 60%` of `--num-ctx`) |
| `--strict-options` | `GRASS_STRICT_OPTIONS` | flag | off | Legacy-only opt-in for strict closed-enum validation; exits `2` when combined with `manual-kb`, `planned`, or `autonomous` |
| `--ablation-dirs` | — | path list | *none* | Comma-separated output directories (up to 4 modes) for `--report-only` ablation |

### Validation Rules (`ExecutionConfig.config_errors()`)

- `--pipeline` is case-sensitive and restricted to `("legacy", "manual-kb", "planned", "autonomous")`; any other value exits `2`.
- `--max-tool-calls` (`max_tool_calls`) must satisfy `1 <= max_tool_calls <= 12` (`MIN_MAX_TOOL_CALLS = 1`, `MAX_MAX_TOOL_CALLS = 12`). Any value outside `1..12` exits `2` before any inference occurs.
- `tool_timeout_s` (default `15`, configurable via `GRASS_TOOL_TIMEOUT` or `ExecutionConfig.tool_timeout_s`) must be `> 0`; `<= 0` exits `2`.
- `--strict-options` combined with `--pipeline autonomous` exits `2` because strict closed-enum and flag validation (`effective_strict_options() == True`) is mandatory and always active in `manual-kb`, `planned`, and `autonomous`.
- `--planner-model` is validated only when `pipeline == "planned"`; in `legacy`, `manual-kb`, and `autonomous` it is ignored without error.

## 3. Mode Interactions

| Combination | Behavior |
|---|---|
| `--pipeline autonomous` (defaults) | Zero upfront manual cards; up to 6 read-only tool calls; 8,192 context with 3,686-token manual budget; strict enum validation active |
| `--pipeline autonomous --strict-options` | Argument error, exit `2` (strict options are always active in `autonomous`) |
| `--pipeline autonomous --planner-model <any>` | Accepted and ignored (no planner runs in `autonomous` mode) |
| `--pipeline legacy --max-tool-calls 8` | Accepted; does not alter legacy generation or legacy `ResumeKey` matching |
| `--report-only --ablation-dirs dir1,dir2,dir3,dir4` | Valid when each directory has `run_summary.json` and distinct `pipeline` values (`legacy`, `manual-kb`, `planned`, `autonomous`); duplicate modes exit `2` |

## 4. Pre-Flight Requirements (`grass_agent/preflight.py`)

`check_knowledge_db(config, pipeline)` applies the exact same schema-v2 and provenance checks to `autonomous` as to `manual-kb` and `planned`:
- Requires `db_meta` table with `schema_version == "2"`.
- Requires non-empty provenance keys `("source", "built_at", "content_hash", "gisbase")`.
- Requires `db_meta.grass_version` to match the installed GRASS version (`grass --version`).
- On any mismatch or missing key, exits `3` (`EXIT_MISSING_DEPENDENCY`) with `REBUILD_HINT`.

## 5. Resume Key Contract (`grass_agent/results.py`)

A persisted `case_result.json` is reusable only when `ResumeKey.matches(current_key)` returns `True`:

| Field | Rule |
|---|---|
| `model` | Exact match |
| `effective_static_retries` / `effective_runtime_retries` | Exact match |
| `timeout` / `attempt1_source` / `harness` | Exact match |
| `pipeline` | Exact match (`legacy` \| `manual-kb` \| `planned` \| `autonomous`) |
| `num_ctx` / `effective_manual_budget` | Exact match |
| `max_tool_calls` | Exact match when `pipeline == "autonomous"` (ignored when `pipeline != "autonomous"` so all existing Gate 2/3 and Feature 004 artifacts remain 100% compatible) |
