---

description: "Task list for Feature 005: Autonomous ReAct Tool-Query Pipeline Mode (--pipeline autonomous)"
---

# Tasks: Autonomous ReAct Tool-Query Pipeline Mode (`--pipeline autonomous`)

**Input**: Design documents from `/specs/005-autonomous-react-pipeline/`

**Prerequisites**: plan.md (required), spec.md (required), research.md, data-model.md, contracts/ (cli.md, tools.md, react-loop.md, reporting.md), quickstart.md, `.specify/memory/constitution.md` (currently `v1.4.0`)

**Tests**: Explicitly requested — plan.md defines three new deterministic test suites (`tests/test_autonomous_tools.py`, `tests/test_autonomous_react.py`, `tests/test_autonomous_healing_reporting.py`) and a zero-regression baseline of 515 existing tests. Tests are written FIRST (TDD) within each story phase.

**Organization**: Tasks grouped by user story (spec.md P1 → P2 → P3) so each story is independently implementable and testable.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story the task belongs to (US1, US2, US3)
- All file paths are repository-root-relative (flat single-project layout per plan.md)

## Path Conventions

- Single project: source modules at repo root (`config.py`, `llm_provider.py`, `code_generator.py`, `rag_retriever.py`) and in `grass_agent/`, harness in `benchmarks/`, tests in `tests/`
- New runtime module: `grass_agent/autonomous.py`
- New artifacts: `benchmarks/output_execution/<case_id>/attempt_N.trace.json`

---

## Phase 1: Setup (Shared Infrastructure & Governance)

**Purpose**: Constitution amendment, pipeline-mode configuration, CLI flags, and pre-flight contracts that all user stories depend on.

- [X] T001 Amend `.specify/memory/constitution.md` from `v1.4.0` to `v1.5.0` as a MINOR amendment (FR-001): add a `Sync Impact Report` comment block (version change `1.4.0 → 1.5.0` style mirroring the v1.3.0 → v1.4.0 precedent), name `005-autonomous-react-pipeline` (Step C) as the current milestone replacing the Feature 004 "Current Focus" bullet, authorize bounded read-only pre-synthesis knowledge-base and dataset layer inspection tool calls in `--pipeline autonomous` while preserving the offline mandate, zero-chat executable-Python final-output contract, and `PERMANENT` immutability, and update the footer to `**Version**: 1.5.0 | **Ratified**: 2026-09-22 | **Last Amended**: 2026-11-30`
- [X] T002 [P] Add `max_tool_calls: int = 6` and `tool_timeout_s: int = 15` to `GenerationConfig` in `config.py` (additive defaulted fields, appended last for backward compatibility)
- [X] T003 [P] Extend `grass_agent/config.py`: add `PIPELINE_AUTONOMOUS = "autonomous"` to `PIPELINE_MODES`, constants `DEFAULT_MAX_TOOL_CALLS = 6`, `MIN_MAX_TOOL_CALLS = 1`, `MAX_MAX_TOOL_CALLS = 12`, `DEFAULT_TOOL_TIMEOUT_S = 15`, env parsing for `GRASS_MAX_TOOL_CALLS` / `GRASS_TOOL_TIMEOUT`, make `effective_strict_options()` return `True` for `pipeline in ("manual-kb", "planned", "autonomous")`, and extend `ExecutionConfig.config_errors()` so out-of-range `max_tool_calls` (must satisfy `1 <= max_tool_calls <= 12`), `tool_timeout_s <= 0`, and `--strict-options` combined with `--pipeline autonomous` all exit `2` before any inference (contracts/cli.md §2)
- [X] T004 [P] Extend `check_knowledge_db` in `grass_agent/preflight.py` to require the same schema-v2 `db_meta` (`schema_version == "2"`), non-empty provenance keys `("source", "built_at", "content_hash", "gisbase")`, and matching `grass_version` checks for `pipeline in ("manual-kb", "planned", "autonomous")`, exiting `3` with `REBUILD_HINT` on mismatch (FR-006, contracts/cli.md §4)
- [X] T005 [P] Add `--max-tool-calls` (int, default `6`, env `GRASS_MAX_TOOL_CALLS`) to `build_parser()` and `resolve_config()` in `benchmarks/run_gate2.py` per contracts/cli.md §2
- [X] T006 [P] Add configuration validation tests to `tests/test_autonomous_react.py` (write FIRST, ensure they FAIL before T002–T005): `--max-tool-calls` values outside `1..12` exit `2`, `--strict-options` combined with `--pipeline autonomous` exits `2`, `tool_timeout_s <= 0` exits `2`, `--pipeline legacy` remains the default with unchanged behavior, and `--pipeline autonomous --planner-model <any>` is accepted and ignored

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Provider-level tool-calling support that BOTH US1 (interactive inspection) and US2 (guardrails) depend on.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T007 [P] Add unit tests for the provider tool-calling interface to `tests/test_autonomous_react.py` (write FIRST, ensure they FAIL): native `tool_calls` extraction from object attributes (`tc.function.name` / `tc.function.arguments`) and dict payloads, JSON-string `arguments` decoding, deterministic `parse_text_tool_calls()` fallback for `〔...〕` blocks, fenced `json` blocks, and standalone `{"name": ..., "arguments": ...}` / `{"tool": ..., "args": ...}` objects (or arrays), `TypeError` retry when the Ollama client rejects `tools=`, and token stats passthrough from `prompt_eval_count` / `eval_count` (0 when omitted, never fabricated)
- [X] T008 Add `ToolCallRequest` dataclass (`name: str`, `arguments: dict`), `parse_text_tool_calls()`, and `OllamaProvider.chat_with_tools(messages, tools=None, options=None) -> tuple[str, list[ToolCallRequest], dict[str, int]]` to `llm_provider.py`, following the resolution order in contracts/react-loop.md §1 (native `response.message.tool_calls` first; structured-text fallback only when `tools` provided, native `tool_calls` empty, and content does not already contain a `grass.tools` script; clean retry without `tools=` on `TypeError`; apply `config.timeout` (default `120s`) per provider turn and surface provider timeouts for clean fallback), keeping existing `chat()` and `chat_with_stats()` signatures byte-for-byte unchanged

**Checkpoint**: Foundation ready — user story implementation can now begin in parallel.

---

## Phase 3: User Story 1 — On-Demand Knowledge Base and Layer Inspection via ReAct Loop (Priority: P1) 🎯 MVP

**Goal**: A GIS analyst runs `--pipeline autonomous` and the agent interactively queries the local offline GRASS 8.5 knowledge base (`search_modules`, `get_manual_card`) and inspects active dataset raster/vector metadata (`describe_raster`, `describe_vector`) on demand before emitting strictly executable `grass.tools` Python code — zero upfront manual cards, zero outbound network, zero `PERMANENT` mutation.

**Independent Test**: Run `--pipeline autonomous` offline across single-step and multi-step prompts (including `pilot_tc_08`, `pilot_tc_14`, `pilot_tc_32`); verify the agent invokes read-only tools during reasoning, pivots away from incompatible tools (e.g., `r.reclass` on `FCELL` slope rasters), leaves `PERMANENT` untouched, and emits only executable `grass.tools` Python code.

### Tests for User Story 1 (write FIRST, ensure they FAIL)

- [X] T009 [P] [US1] Add unit/contract tests for `search_modules` and `get_manual_card` to `tests/test_autonomous_tools.py` per contracts/tools.md §2–§3: empty query returns `status="invalid_args"` without calling embeddings; `limit` coerced to `int` (default `8`) and clamped to `min(12, max(1, limit))`; delegation to `provider.generate_embeddings()` + `retriever.retrieve()`; `get_manual_card` normalizes `tools.` prefix, dotted and underscore forms (`r_recode` → `r.recode`, `v_clean` → `v.clean`); unknown module returns `status="not_found"` listing up to `5` closest real module names; budgeted rendering via `render_manual_cards()` never silently truncates mandatory sections
- [X] T010 [P] [US1] Add unit/contract tests for `describe_vector` and `describe_raster` to `tests/test_autonomous_tools.py` per contracts/tools.md §4–§5 and data-model.md §2–§3: upfront `MapInventory` gating rejects unknown maps, non-`PERMANENT` `@mapset` qualifiers, and path-traversal names (`/`, `..`) without launching GRASS and lists available maps of that type (noting cross-type matches); `@PERMANENT` suffix stripping; geometry-only vectors return `columns: []` with topology counts intact; `subprocess.TimeoutExpired` returns `status="timeout"`; results cached per `(dataset_path, map_type, map_name)`; `FCELL`/`DCELL` observations include the explicit integer-only domain hint

### Implementation for User Story 1

- [X] T011 [US1] Create `grass_agent/autonomous.py` with the four JSON Schema `TOOL_SCHEMAS` definitions verbatim from contracts/tools.md §1–§5, the `ToolCallRecord` dataclass (`turn`, `tool`, `args`, `canonical_key`, `status` in `"ok" | "duplicate" | "not_found" | "invalid_args" | "unknown_tool" | "budget_exceeded" | "timeout" | "error"`, `observation`, `tokens`, optional `cached`), the per-run layer metadata cache keyed by `(str(dataset_project), map_type, canonical_name)`, and allowlist dispatch that returns `status="unknown_tool"` for any tool outside the four-tool allowlist
- [X] T012 [US1] Implement `search_modules(query, limit=8)` in `grass_agent/autonomous.py`: strip query (empty → `status="invalid_args"` with `"Error: search_modules requires a non-empty 'query' string."`), clamp limit to `1..12`, call `provider.generate_embeddings(query)` + `retriever.retrieve(query, embedding, k=limit)` directly from `rag_retriever.py`, and return the compact numbered observation format from contracts/tools.md §2
- [X] T013 [US1] Implement `get_manual_card(module_name)` in `grass_agent/autonomous.py`: strip `tools.` prefix, normalize underscore → dotted form on miss, look up via `retriever.get_manual()` (fallback `retriever.get_tool()`), on miss return `status="not_found"` with up to `5` closest real module names, on hit build `family_alternatives(record.name, retriever, limit=2)` and render through `render_manual_cards()` (`grass_agent/manual_context.py`) within the 45% documentation budget, returning `status="budget_exceeded"` when the card's mandatory sections would overflow the remaining budget (contracts/tools.md §3)
- [X] T014 [US1] Implement `describe_vector(map_name)` in `grass_agent/autonomous.py`: canonicalize name (strip whitespace and optional `@PERMANENT`), gate against `MapInventory.vectors` without launching GRASS on miss (structured `status="not_found"` listing available vectors and cross-type raster note), on hit run `grass --tmp-mapset <dataset_project> --exec v.info -t map=<name>@PERMANENT` and `v.info -c` each with `timeout=tool_timeout_s` (15s), parse topology (`points`, `lines`, `boundaries`, `centroids`, `areas`, `islands`, `primitives`, `map3d` → `is_3d`) and ordered `{"name", "sql_type"}` columns (empty list when no DB connection is defined), cache per `(dataset_path, "vector", map_name)`, and return the rendered observation from data-model.md §2
- [X] T015 [US1] Implement `describe_raster(map_name)` in `grass_agent/autonomous.py`: same gating/caching pattern against `MapInventory.rasters`, run `grass --tmp-mapset <dataset_project> --exec r.info -g -r map=<name>@PERMANENT` within the 15s timeout (sequential `r.info -g` then `r.info -r` if a build rejects combined flags), parse `datatype` (`CELL`/`FCELL`/`DCELL`), region (`north`, `south`, `east`, `west`, `nsres`, `ewres`, `rows`, `cols`), and range (`min`, `max`), include the explicit domain hint when `datatype in ("FCELL", "DCELL")`, and return the rendered observation from data-model.md §3
- [X] T016 [US1] Implement the `AutonomousPipeline` Attempt-1 ReAct turn loop in `grass_agent/autonomous.py` per contracts/react-loop.md §2–§3 and data-model.md §12.1: seed messages with the system prompt + task + `### Available Dataset Maps` inventory block and ZERO pre-injected manual cards (FR-007), dispatch turns via `provider.chat_with_tools(messages, tools=TOOL_SCHEMAS)`, append tool observations, accept direct turn-1 Python code emission immediately (`react_turns = 1`, `tool_call_count = 0`, `autonomous_fallback = False`), transition to the final tool-free synthesis turn, and pass all emitted code through `extract_python_code()` + `normalize_dotted_calls()` so no tool JSON, observations, or prose leak into the final script (FR-018) (depends on T011–T015)
- [X] T017 [P] [US1] Add `AUTONOMOUS_SYSTEM_PROMPT` (the four ReAct instructions from contracts/react-loop.md §2) and additive defaulted autonomous fields to `PipelineGenerationResult` in `code_generator.py` per data-model.md §6: `react_turns=0`, `tool_calls=[]`, `tool_call_count=0`, `duplicate_tool_calls=0`, `inspected_maps=[]`, `layer_metadata_block=""`, `autonomous_fallback=False`, `fallback_reason=""`, `react_prompt_tokens=0`, `react_completion_tokens=0`, `react_trace=None`
- [X] T018 [US1] Dispatch `pipeline == "autonomous"` in `generate_result()` to `AutonomousPipeline` and enable strict validation for `pipeline in ("manual-kb", "planned", "autonomous")` in `validate_api()` in `code_generator.py` (depends on T016, T017)
- [X] T019 [US1] Wire `AutonomousPipeline` into `run_case()` in `benchmarks/run_gate2.py` so `--pipeline autonomous` executes Attempt 1 through the ReAct loop with the resolved `MapInventory` block, `max_tool_calls`, and `tool_timeout_s` (depends on T016, T018)
- [X] T020 [US1] Validate User Story 1 independently per `specs/005-autonomous-react-pipeline/quickstart.md` Scenario 6 (smoke variant with `qwen2.5-coder:3b` on `pilot_tc_32`): verify the agent calls `describe_raster`/`get_manual_card` on demand, pivots to `r.recode`/`r.mapcalc`/file-or-stream rules for `FCELL`/`DCELL` input, makes zero outbound network connections, leaves the `PERMANENT` hash unchanged, and the final script is pure executable `grass.tools` Python

**Checkpoint**: User Story 1 fully functional and independently testable — the core Step C value proposition (MVP deliverable).

---

## Phase 4: User Story 2 — Bounded ReAct Guardrails, Deterministic Fallbacks, and Repair Integration (Priority: P2)

**Goal**: A maintainer runs `--pipeline autonomous` across the approved model stack (`qwen2.5-coder:7b`, `14b`, `32b`, `:3b` smoke) under 8,192/16,384-token windows with strict bounds: tool-call ceiling (default `6`, `1..12`), in-loop duplicate rejection, cumulative token budgets, clean zero-tier-charge `manual-kb` fallback, and single-shot `Healer` repair enriched with Attempt 1's gathered evidence.

**Independent Test**: Run `autonomous` mode with simulated duplicate tool calls, unknown map/module queries, exhausted turn budgets, malformed tool-call payloads, and tight budgets; verify duplicate calls are rejected in-loop, unknown targets return structured diagnostics, exhausted loops fall back cleanly without consuming a repair tier, and the ledger never exceeds `1 + static_limit + runtime_limit`.

### Tests for User Story 2 (write FIRST, ensure they FAIL)

- [X] T021 [P] [US2] Add guardrail unit tests to `tests/test_autonomous_react.py` per contracts/react-loop.md §3–§4: every tool request recorded in `tool_calls` — executed or rejected duplicate — increments `tool_call_count` and consumes `max_tool_calls` (default `6`, range `1..12`), so `tool_call_count == len(tool_calls)` and neither value exceeds the ceiling; a duplicate `(tool_name, json.dumps(normalized_args, sort_keys=True))` call is rejected without re-executing the tool, is recorded with `status="duplicate"`, increments both counters, and returns the duplicate notice; two consecutive duplicates force exactly one tool-free synthesis, leaving `autonomous_fallback=False` when it emits valid code and setting `"consecutive_duplicate_tool_calls"` only when it does not; total LLM turns never exceed `max_react_turns = max_tool_calls + 2` (default `8`); two consecutive empty/malformed/unparsed non-tool responses or reaching `max_react_turns` without code triggers `"no_progress_stall"`; a `config.timeout` provider timeout (default `120s`) triggers `"provider_timeout"`; cumulative `get_manual_card` tokens stay within `manual_context_tokens` (`int(0.45 * num_ctx)` = `3686` at 8192, `7372` at 16384) with `status="budget_exceeded"` on overflow; the `0.85 * num_ctx` cumulative context guard closes tool calling; stalled/exhausted loops fall back to `manual-kb` synthesis with `autonomous_fallback=True`, a recorded `fallback_reason` (`"max_tool_calls_exhausted_without_code"`, `"consecutive_duplicate_tool_calls"`, `"no_progress_stall"`, `"provider_timeout"`, `"empty_or_invalid_synthesis"`, or `"provider_tool_error"`), preserved telemetry, and zero static/runtime tier charge
- [X] T022 [P] [US2] Add `Healer` integration tests to `tests/test_autonomous_healing_reporting.py` per contracts/react-loop.md §5 and data-model.md §10: when `RepairContext.layer_metadata` is non-empty, `to_user_message()` renders a `### Inspected Layer Metadata (authoritative)` block; when it is empty (all `legacy`, `manual-kb`, `planned` runs), the repair prompt is byte-for-byte unchanged; Attempt 2+ never re-enters the ReAct loop (`react_turns == 0`, `tool_call_count == 0`) and charges its producing tier

### Implementation for User Story 2

- [X] T023 [US2] Enforce the per-attempt request ceiling and finite turn bound in `AutonomousPipeline` in `grass_agent/autonomous.py` (FR-014): every recorded tool request — executed or rejected duplicate — increments `tool_call_count` and consumes `max_tool_calls`; multi-call responses are truncated to the remaining budget; enforce `max_react_turns = max_tool_calls + 2`; detect two consecutive empty/malformed/unparsed non-tool responses or turn exhaustion without code and route to `manual-kb` fallback with `"no_progress_stall"`; reaching the tool ceiling disables tool calls and issues the final synthesis turn `"Tool budget reached. Emit ONLY the executable grass.tools Python script now."` (depends on T016)
- [X] T024 [US2] Implement canonical duplicate tool-call rejection in `grass_agent/autonomous.py` (FR-015): identity key `(tool_name, json.dumps(normalized_args, sort_keys=True))`; duplicates never re-execute the underlying retriever or GRASS subprocess, but record `status="duplicate"` and increment `tool_call_count`, `duplicate_tool_calls`, and `consecutive_duplicates`; return the deterministic duplicate notice; at `consecutive_duplicates >= 2`, force exactly one tool-free synthesis turn; keep `autonomous_fallback=False` when that synthesis emits valid code, and set `"consecutive_duplicate_tool_calls"` only when it fails (depends on T023)
- [X] T025 [US2] Implement cumulative budget tracking in `grass_agent/autonomous.py` (FR-016): deduplicate manual cards by module name across turns, re-validate cumulative tokens through `render_manual_cards(collected_records, budget=manual_budget, num_ctx=num_ctx, alternatives=collected_alternatives)` with fail-closed mandatory sections, return `status="budget_exceeded"` advising immediate synthesis when a new card would overflow, and close tool calling when cumulative message tokens plus the latest `prompt_tokens` exceed `int(0.85 * num_ctx)` (depends on T023)
- [X] T026 [US2] Implement the clean `manual-kb` fallback in `grass_agent/autonomous.py` (FR-017): trigger it when the final synthesis turn yields empty/unparseable code, after two consecutive empty/malformed/unparsed non-tool responses (`fallback_reason="no_progress_stall"`), when `max_react_turns` is reached without code (`"no_progress_stall"`), on a provider request timeout (`"provider_timeout"`), or when the provider otherwise fails during tool calling; for two consecutive duplicate calls, run exactly one forced tool-free synthesis first and use `"consecutive_duplicate_tool_calls"` only if that synthesis fails to emit valid code. Invoke `manual-kb` single-shot synthesis seeded with all gathered `ManualCard`s and the `layer_metadata_block` (supplemented by top-k `retriever.retrieve()` cards when none were fetched), set `autonomous_fallback=True` with the applicable `fallback_reason`, preserve all recorded telemetry, and charge zero static/runtime repair tiers (depends on T025)
- [X] T027 [US2] Add `layer_metadata: str = ""` to `RepairContext` and render the `### Inspected Layer Metadata (authoritative)` block in `Healer.build_context()` in `grass_agent/healing.py`, keeping the repair prompt byte-for-byte unchanged when the field is empty (data-model.md §10)
- [X] T028 [US2] Preserve Attempt 1's `layer_metadata_block` and gathered manual cards in `run_case()` in `benchmarks/run_gate2.py` and pass them into `healer.build_context(..., layer_metadata=last_layer_metadata_block)` on Attempt 2+ single-shot repairs, without re-entering the ReAct loop (FR-019) (depends on T019, T027)
- [X] T029 [US2] Validate User Story 2 independently per `specs/005-autonomous-react-pipeline/quickstart.md` Scenario 3: `.venv/bin/python -m pytest tests/test_autonomous_react.py -q` passes, and simulated duplicate/exhaustion/malformed-payload runs confirm ceiling enforcement, duplicate rejection, structured unknown-target diagnostics, zero-tier-charge fallback, and the `1 + static_limit + runtime_limit` candidate ceiling

**Checkpoint**: User Stories 1 AND 2 both work independently; every Gate 3 budget and safety invariant is preserved under `autonomous` mode.

---

## Phase 5: User Story 3 — Auditable Tool-Call Telemetry, Resume Isolation, and Four-Mode Ablation (Priority: P3)

**Goal**: Every persisted case record captures the ordered tool-call trace, turns, inspected layers, duplicates, token usage, and fallback events; resumed runs isolate `pipeline` and `max_tool_calls`; the Gate 3 report renders a four-way ablation across `legacy`, `manual-kb`, `planned`, and `autonomous`.

**Independent Test**: Run `autonomous` mode to produce persisted artifacts, inspect `case_result.json` + `attempt_N.trace.json` for complete telemetry, attempt a cross-mode resume to confirm rejection, and generate a `--report-only` four-mode ablation report from persisted artifacts only.

### Tests for User Story 3 (write FIRST, ensure they FAIL)

- [X] T030 [P] [US3] Add serialization/invariant integration tests to `tests/test_autonomous_healing_reporting.py` per contracts/reporting.md §1–§4: `Attempt` loads with defaulted Feature 005 fields (`react_turns=0`, `tool_calls=[]`, `tool_call_count=0`, `duplicate_tool_calls=0`, `inspected_maps=[]`, `autonomous_fallback=False`, `react_prompt_tokens=0`, `react_completion_tokens=0`) from all historical Gate 2/Gate 3/Feature 004 `case_result.json` files; `attempt_N.trace.json` is written atomically with the full data-model.md §4 payload; `_check_pipeline_invariants` enforces `P7` (four valid modes), cross-mode isolation `P11`/`P12` (`react_turns == 0`, `tool_call_count == 0`, `tool_calls == []`, `duplicate_tool_calls == 0`, `autonomous_fallback is False` outside `autonomous`; `planned_tools == []` inside `autonomous`) and autonomous bounds (`tool_call_count == len(tool_calls)` with rejected duplicates recorded and counted, `0 <= tool_call_count <= max_tool_calls`, `0 <= react_turns <= max_tool_calls + 2`, duplicate count equals `sum(1 for c in tool_calls if c.get("status") == "duplicate")`); a populated non-default `PipelineGenerationResult` flowing through `run_case()` produces a persisted `Attempt` whose `react_turns`, `tool_calls`, `tool_call_count`, `duplicate_tool_calls`, `inspected_maps`, `autonomous_fallback`, `react_prompt_tokens`, and `react_completion_tokens` exactly match the generation result; `ResumeKey.matches()` isolates `pipeline == "autonomous"` and `max_tool_calls` while legacy/Feature 004 keys default `max_tool_calls = 6` and still match
- [X] T031 [P] [US3] Add reporting integration tests to `tests/test_autonomous_healing_reporting.py` per contracts/reporting.md §5: `RunSummary` aggregates `max_tool_calls`, `react_turns_total`, `tool_calls_total`, `duplicate_tool_calls`, `layer_inspections`, `autonomous_fallbacks`; `render_gate3_markdown()` emits the `ReAct turns`, `Tool calls`, `Duplicate tool calls`, `Layer inspections`, `Autonomous fallbacks` diagnostics rows; `render_pipeline_ablation()` renders the four-mode table with separate denominators and defaults new columns to `0` for Feature 004 callers; a socket-level offline audit confirms zero outbound connections during an `autonomous` case; `Attempt.prompt_tokens` records only the final synthesis turn so `attempt.prompt_tokens > num_ctx` remains an exact single-window overflow signal

### Implementation for User Story 3

- [X] T032 [US3] Extend `grass_agent/results.py`: append the defaulted autonomous fields to `Attempt` after `planner_completion_tokens` (data-model.md §7), add `max_tool_calls: int = 6` to `ResumeKey` compared in `matches()` only when `pipeline == "autonomous"` (data-model.md §8), add `trace_artifact_path()` and `save_trace_artifact()` writing `attempt_<N>.trace.json` atomically via `write_atomic()` (data-model.md §4), and extend `_check_pipeline_invariants()` with the `P7`/`P11`/`P12` rules from contracts/reporting.md §4, including `tool_call_count == len(tool_calls)` where rejected duplicates are recorded and counted, `tool_call_count <= max_tool_calls`, and `react_turns <= max_tool_calls + 2`
- [X] T033 [US3] Extend `grass_agent/reporting.py`: add the six `RunSummary` aggregates (`max_tool_calls=6`, `react_turns_total=0`, `tool_calls_total=0`, `duplicate_tool_calls=0`, `layer_inspections=0`, `autonomous_fallbacks=0`) and wire them in `aggregate()`, render autonomous diagnostics rows in `render_gate3_markdown()`, and extend `ablation_row()` / `render_pipeline_ablation()` so the table compares `legacy`, `manual-kb`, `planned`, and `autonomous` with the columns `Tool calls | Layer inspections | Auto fallbacks | Tool swaps` defaulting to `0` for existing callers (contracts/reporting.md §5)
- [X] T034 [US3] In `run_case()` in `benchmarks/run_gate2.py`, explicitly copy `react_turns`, `tool_calls`, `tool_call_count`, `duplicate_tool_calls`, `inspected_maps`, `autonomous_fallback`, `react_prompt_tokens`, and `react_completion_tokens` from Attempt 1's `PipelineGenerationResult` onto the persisted `Attempt` in `case_result.json`; persist `attempt_N.trace.json` via `save_trace_artifact()`; and record autonomous run metadata (`max_tool_calls`, `tool_timeout_s`) (depends on T028, T032)
- [X] T035 [US3] Pass `max_tool_calls` into `ResumeKey` construction and forward the autonomous aggregates in `_summary_for_directory()` in `benchmarks/run_gate3.py` (depends on T032, T033)
- [X] T036 [US3] Validate User Story 3 independently per `specs/005-autonomous-react-pipeline/quickstart.md` Scenario 7: `.venv/bin/python -m benchmarks.run_gate3 --report-only --ablation-dirs benchmarks/output_legacy,benchmarks/output_manual_kb,benchmarks/output_planned,benchmarks/output_autonomous --report-path benchmarks/gate3_four_mode_ablation.md` renders four rows with separate denominators without invoking Ollama, GRASS, or network sockets; and a cross-mode resume attempt (`autonomous` output directory under `--pipeline legacy`) is rejected and re-evaluated cleanly

**Checkpoint**: All user stories independently functional; telemetry auditable end-to-end.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Zero-regression verification and end-to-end validation across all four pipeline modes.

- [X] T037 Run the full regression suite `.venv/bin/python -m pytest -q` and confirm all 515 pre-existing tests plus the new `tests/test_autonomous_tools.py`, `tests/test_autonomous_react.py`, and `tests/test_autonomous_healing_reporting.py` suites pass with zero regressions (SC-007)
- [X] T038 Verify `--pipeline legacy` remains byte-for-byte unchanged: legacy generation prompts, `ResumeKey` matching, and persisted `case_result.json` outputs for legacy/manual-kb/planned runs are identical pre/post Feature 005, and all historical `case_result.json` artifacts from Gate 2, Gate 3, and Feature 004 deserialize cleanly and pass `check_invariants()` (SC-007, I1)
- [X] T039 [P] Run the `specs/005-autonomous-react-pipeline/quickstart.md` validation (Scenarios 1–7) plus the three-case local `--pipeline autonomous` smoke (Scenario 6: `qwen2.5-coder:32b`, `--num-ctx 8192`, `--max-tool-calls 6`, `-k pilot_tc_08,pilot_tc_14,pilot_tc_32`) confirming `pilot_tc_32` pivots away from inline `r.reclass`, zero context-overflow events, and zero silent mandatory-section truncation (SC-005); this smoke is not the full SC-003 semantic validation
- [X] T040 [P] Confirm the offline and immutability invariants end-to-end (SC-001, SC-006): the automated socket audit reports zero outbound network connections, `permanent_hash_before == permanent_hash_after` across the full pilot run, zero leaked scratch mapset directories, and 100% of final scripts contain only valid Python syntax using `grass.tools` with zero leaked tool-call JSON or duplicate executions
- [X] T041 [US3] Run the full 10-case SC-003 GPU pilot using `benchmarks/benchmark_prompts_pilot10.json` on `lincalc-04` for both `qwen2.5-coder:14b` and `qwen2.5-coder:32b`; before each model run, require `nvidia-smi` to show no active compute processes (idle GPU check) and record the check output. Confirm `pilot_tc_32` obtains `Pass@Semantic`, the 32B run achieves at least `9/10` `Pass@Semantic`, and it never falls below the `8/10` `manual-kb` baseline; retain per-case `case_result.json` and `attempt_N.trace.json` artifacts (SC-003)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately. T001–T006 mostly parallel (T006 tests written first against T002–T005).
- **Foundational (Phase 2)**: Depends on Phase 1 (config constants from T002/T003). BLOCKS all user stories.
- **User Stories (Phases 3–5)**: All depend on Phase 2 completion.
  - US1 → US2 → US3 sequentially recommended (US2 guardrails extend the US1 loop; US3 wires persistence into the US2-era `run_case`), though test-writing tasks within each story are parallelizable.
- **Polish (Phase 6)**: Depends on all user stories being complete. T041 runs after T039/T040 and requires an idle GPU on `lincalc-04`.

### User Story Dependencies

- **US1 (P1)**: Can start after Phase 2 — no dependencies on other stories. Core MVP.
- **US2 (P2)**: Depends on US1's `AutonomousPipeline` loop, tool implementations, and `run_gate2.py` wiring (T011–T019); the healer handoff (T028) depends on T027.
- **US3 (P3)**: Depends on US1 + US2 for `layer_metadata_block`, fallback telemetry, and `run_case()` state (T034 depends on T028); reporting/invariant work (T032, T033) depends only on Phase 2 and the data contracts and could start in parallel with US2 by a second developer with care.

### Within Each User Story

- Tests MUST be written first and FAIL before implementation ([P] test tasks run in parallel).
- Tool schemas/module skeleton before individual tool implementations; tool implementations before the pipeline loop; loop before `code_generator.py` dispatch; dispatch before harness wiring.
- Same-file tasks (`grass_agent/autonomous.py`, `code_generator.py`, `benchmarks/run_gate2.py`) are deliberately sequential — do not run them in parallel.

### Parallel Opportunities

- Phase 1: T002, T003, T004, T005, T006 are all different files — fully parallel.
- Phase 2: T007 (tests) and T008 (implementation) touch different files — parallel with TDD.
- US1: T009, T010 (tests) and T017 (code_generator fields) are parallel with each other; T011–T016 and T018–T019 are sequential (same files).
- US2: T021, T022 (tests, two different files) are parallel; T027 (healing.py) is parallel with T023–T026 (autonomous.py).
- US3: T030, T031 (tests, one file, sequential among themselves) are parallel with nothing else pending except T032/T033 (different files — `results.py` vs `reporting.py`) which can also run in parallel with the tests.
- Phase 6: T039 and T040 are parallel validation sweeps; T041 is the sequential full 10-case GPU pilot after both complete.

---

## Parallel Example: User Story 1

```bash
# Launch all US1 test tasks together (tests first, must FAIL):
Task: "T009 [P] [US1] Unit/contract tests for search_modules + get_manual_card in tests/test_autonomous_tools.py"
Task: "T010 [P] [US1] Unit/contract tests for describe_vector + describe_raster in tests/test_autonomous_tools.py"
Task: "T017 [P] [US1] AUTONOMOUS_SYSTEM_PROMPT + PipelineGenerationResult autonomous fields in code_generator.py"

# Then sequential implementation on grass_agent/autonomous.py:
Task: "T011 [US1] Module skeleton + TOOL_SCHEMAS + ToolCallRecord in grass_agent/autonomous.py"
Task: "T012 [US1] search_modules in grass_agent/autonomous.py"
Task: "T013 [US1] get_manual_card in grass_agent/autonomous.py"
Task: "T014 [US1] describe_vector in grass_agent/autonomous.py"
Task: "T015 [US1] describe_raster in grass_agent/autonomous.py"
Task: "T016 [US1] AutonomousPipeline ReAct turn loop in grass_agent/autonomous.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1: Setup (constitution amendment + config/CLI/preflight)
2. Complete Phase 2: Foundational (`chat_with_tools`)
3. Complete Phase 3: User Story 1 (4 read-only tools + bounded ReAct loop + harness wiring)
4. **STOP and VALIDATE**: quickstart.md Scenario 6 smoke — the agent inspects `FCELL` slope rasters and pivots off `r.reclass` on `pilot_tc_32`
5. Demo-ready: `--pipeline autonomous` is functional end-to-end

### Incremental Delivery

1. Setup + Foundational → foundation ready
2. Add US1 → validate Scenario 6 → **MVP!**
3. Add US2 → validate Scenario 3 (guardrails, fallback, healer handoff)
4. Add US3 → validate Scenario 7 (telemetry, resume isolation, 4-mode ablation)
5. Polish → full `pytest -q` (515 + new), quickstart 1–7, socket/PERMANENT audits

### Parallel Team Strategy

With multiple developers:

1. Team completes Setup + Foundational together
2. Once Foundational is done:
   - Developer A drives US1 (sequential `autonomous.py` chain, then `code_generator.py`, then `run_gate2.py`)
   - Developer B pre-writes US2/US3 test suites (T021/T022/T030/T031) and can start `grass_agent/results.py` (T032) and `grass_agent/reporting.py` (T033) in parallel — different files from the US1 chain
3. After US1 lands, Developer A continues US2 (`autonomous.py` guardrails, `healing.py`, `run_gate2.py`), then US3 harness wiring (T034, T035)
4. Integrate and run Phase 6 validation together

---

## Notes

- [P] tasks = different files, no dependencies on incomplete tasks
- [Story] labels map tasks to spec.md user stories US1 (P1), US2 (P2), US3 (P3) for traceability
- All new `Attempt`/`ResumeKey`/`RunSummary`/`PipelineGenerationResult` fields carry backward-compatible defaults appended last; `case_result.json` stays at `schema_version: 1`
- Every generated script uses `grass.tools` keyword arguments only; the harness-internal `r.info`/`v.info` inspection calls never leak into generated scripts (constitution Principle II/V)
- Verify tests fail before implementing; commit after each task or logical group
- Stop at any checkpoint to validate a story independently
- Avoid: vague tasks, same-file parallel edits, cross-story dependencies that break independence
- Constitution guardrails (`.specify/memory/constitution.md` v1.5.0 after T001): strictly offline (socket audit verifies zero outbound connections), zero-chat final output, `PERMANENT` immutability, two-tier retry ceiling `1 + static_limit + runtime_limit`, SHA-256 byte/AST no-op duplicate rejection, report-only semantic oracle
