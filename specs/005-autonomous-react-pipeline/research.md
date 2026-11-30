# Phase 0 Research: Autonomous ReAct Tool-Query Pipeline Mode

**Date**: 2026-11-30 | **Plan**: [plan.md](./plan.md) | **Spec**: [spec.md](./spec.md)

Every decision below was established by inspecting the existing Feature 004 repository modules (`rag_retriever.py`, `grass_agent/manual_context.py`, `grass_agent/agentic.py`, `grass_agent/healing.py`, `grass_agent/inventory.py`, `grass_agent/results.py`, `grass_agent/reporting.py`, `llm_provider.py`), the local GRASS 8.5.0 CLI (`r.info`, `v.info`), and the Feature 004 ablation findings (`benchmarks/feature004_pilot_report.md`). No unresolved `NEEDS CLARIFICATION` markers remain.

## Environment & Feature 004 Baseline (VERIFIED)

| Fact | Value |
|---|---|
| GRASS installation | GRASS 8.5.0 (`/usr/bin/grass`, `$GISBASE=/usr/lib64/grass85`) |
| Knowledge base | `data/grass_knowledge.db` (schema v2, 541 module records, 3,769 manual sections, XML-validated flags and closed enums) |
| Regression test baseline | 515 passing tests (394 Gate 1–3 tests + 121 Feature 004 tests) |
| Approved model stack | `qwen2.5-coder:7b`, `qwen2.5-coder:14b`, `qwen2.5-coder:32b` (`:3b` for smoke testing); `nomic-embed-text` for embeddings |
| Context & manual budget | Default `num_ctx=8192` with 45% documentation budget (`3686` tokens); opt-in `num_ctx=16384` (`7372` tokens) |
| Feature 004 pilot outcomes | `manual-kb` achieved 9/10 executed and 8/10 semantic on 32B (`pilot_tc_08` and `pilot_tc_14` resolved); `planned` hit a 50% plan-fallback rate (5/10) with `tool_swaps = 0`; `pilot_tc_32` still failed on inline `r.reclass` rules |

---

## R1. Direct Reuse of Knowledge Base and ManualCard Infrastructure

**Decision**: Back `search_modules(query, limit=8)` and `get_manual_card(module_name)` directly with `GrassToolsRetriever` (`rag_retriever.py`), `OllamaProvider.generate_embeddings()` (`llm_provider.py`), and `render_manual_cards()` / `build_card()` (`grass_agent/manual_context.py`). Do not introduce duplicate SQLite connections, custom SQL queries, or parallel manual-card formatting logic.

**Rationale**:
- `GrassToolsRetriever.retrieve(query, query_embedding, k=limit)` already implements hybrid search combining keyword overrides, `sqlite-vec` cosine distance, synonym-expanded lexical SQL `LIKE` matching (supporting both dotted `v.rast.stats` and underscore `v_rast_stats` names), category boosts, modern wrapper preferences, and functional-step anti-crowding.
- `GrassToolsRetriever.get_manual(name)` and `family_alternatives(name, retriever, limit=2)` already retrieve complete schema-v2 `ToolDoc` records and curated `TOOL_FAMILIES` alternatives (`reclassify: r.reclass, r.recode, r.mapcalc`, `clean: v.clean, v.edit, v.generalize`, etc.).
- `render_manual_cards()` in `grass_agent/manual_context.py` already enforces the deterministic priority order (API signature → module flags → parameters with Python types, defaults, and closed `Literal[...]` enums → top-3 deterministic `NOTES` constraints → worked examples → functional alternatives) and the 45% token budget with fail-closed mandatory sections.

**Alternatives considered**:
- *Writing separate FTS/SQL queries inside the ReAct module*: duplicates `rag_retriever.py` ranking logic and risks divergence between `manual-kb` and `autonomous`. Rejected.
- *Returning raw unbudgeted manual sections from `get_manual_card`*: a single `r.mapcalc` or `r.reclass` manual is 5k–12k tokens and would immediately overflow an 8,192-token context window. Rejected.

---

## R2. Read-Only Layer Inspection via GRASS Subprocess Helpers (`describe_vector`, `describe_raster`)

**Decision**: Implement `describe_vector(map_name)` and `describe_raster(map_name)` in `grass_agent/autonomous.py` (or a dedicated helper imported by `autonomous.py`) as read-only GRASS subprocess helpers (`v.info -t` / `v.info -c` and `r.info -g` / `r.info -r`) executed inside an ephemeral `--tmp-mapset` session against `<map_name>@PERMANENT`, gated by an upfront inventory check against `MapInventory` and protected by a 15-second per-tool timeout and per-run in-memory cache.

**Mechanics**:
1. **Upfront Inventory Validation**: Strip any optional `@PERMANENT` suffix and whitespace. Reject empty names, non-PERMANENT `@mapset` qualifiers, or names not present in `inventory.vectors` (for `describe_vector`) or `inventory.rasters` (for `describe_raster`) immediately **without launching GRASS**. Return a structured `"not found"` observation listing available dataset maps of that type (or closest lexical matches).
2. **Vector Inspection (`describe_vector`)**:
   - Run `grass --tmp-mapset <dataset_project> --exec v.info -t map=<name>@PERMANENT` (15s timeout) to parse `nodes`, `points`, `lines`, `boundaries`, `centroids`, `areas`, `islands`, `primitives`, and `map3d` (`is_3d`).
   - Run `grass --tmp-mapset <dataset_project> --exec v.info -c map=<name>@PERMANENT` (15s timeout) to parse `COLUMN_TYPE|COLUMN_NAME` lines into ordered `{"name": col_name, "sql_type": col_type}` entries. If `v.info -c` reports no database connection for a geometry-only vector, return `columns: []` cleanly while keeping the topology counts from `v.info -t`.
3. **Raster Inspection (`describe_raster`)**:
   - Run `grass --tmp-mapset <dataset_project> --exec r.info -g -r map=<name>@PERMANENT` (15s timeout) to parse `datatype` (`CELL`, `FCELL`, `DCELL`), spatial region (`north`, `south`, `east`, `west`, `nsres`, `ewres`, `rows`, `cols`), and value range (`min`, `max`).
4. **Caching & Immutability**:
   - Cache each result in memory keyed by `(str(dataset_project), map_type, canonical_map_name)` so repeated queries across turns or repair attempts complete in 0 ms without re-spawning GRASS.
   - `--tmp-mapset` creates a throwaway scratch mapset and only reads `<name>@PERMANENT`; `Executor.permanent_hash(dataset_project)` before and after the run proves zero mutation of `PERMANENT`.

**Rationale**:
- Directly solves Failure Pattern 2 (`CELL` vs. `FCELL`/`DCELL` blindness on `pilot_tc_32` and unknown vector attribute column names/types) using GRASS's own authoritative `r.info` and `v.info` modules.
- Upfront `MapInventory` gating ensures hallucinated map names cost 0 subprocess spawns and immediately ground the model in real dataset layer names.

**Alternatives considered**:
- *Allowing arbitrary `g.region` or read-write GRASS commands during ReAct*: violates Principle V's pre-flight execution safety and could mutate state before static validation runs. Rejected.
- *Launching GRASS for unknown map names*: wastes 1–2 seconds per typo only to return a GRASS not-found error without listing available maps. Rejected in favor of upfront `MapInventory` gating.

---

## R3. Ollama Tool-Calling Protocol and Structured-Text Fallback Parser

**Decision**: Extend `OllamaProvider` in `llm_provider.py` with an additive `chat_with_tools(messages, tools=None, options=None)` method that passes `tools` to `ollama_lib.chat(...)` when supported, extracts native `response.message.tool_calls`, and falls back deterministically to parsing structured JSON tool-call payloads from `response.message.content` when `tool_calls` is empty or unsupported.

**Mechanics**:
1. **Native Ollama `tool_calls`**:
   - Pass standard OpenAI/Ollama JSON Schema tool definitions for `search_modules`, `get_manual_card`, `describe_vector`, and `describe_raster`.
   - When `response.message.tool_calls` is non-empty, normalize each entry's `function.name` and `function.arguments` (parsing JSON string arguments if needed).
2. **Deterministic Structured-Text Fallback**:
   - Some local `qwen2.5-coder` templates or quantized tags emit tool calls as JSON objects or `<tool_call>{...}</tool_call>` blocks inside `message.content` with an empty `message.tool_calls` list, or reject the `tools` parameter in older client stubs.
   - If `message.tool_calls` is empty and `message.content` does not contain a Python script (`from grass.tools import Tools` or `tools.`), the fallback parser scans for `<tool_call>...</tool_call>` tags, fenced `json` blocks, or top-level JSON objects containing `{"name": "<tool>", "arguments": {...}}` (or `{"tool": "<tool>", "args": {...}}`).
   - If `ollama_lib.chat` raises `TypeError` on `tools=`, `chat_with_tools` retries via `ollama_lib.chat(model=..., messages=..., options=...)` and uses the structured-text parser so fake providers in unit tests and older client versions work seamlessly.

**Rationale**:
- Guarantees that `qwen2.5-coder:7b`, `14b`, `32b`, and `:3b` (plus fake test providers) can drive the ReAct loop deterministically whether Ollama returns native `tool_calls` or text-embedded JSON tool calls.

**Alternatives considered**:
- *Native `tool_calls` only*: fails whenever a model quantization or unit-test stub emits `<tool_call>` JSON in `content`. Rejected.
- *Prompt-only ReAct (`Thought:/Action:/Action Input:`) without native `tools`*: misses Qwen2.5-Coder's built-in tool-calling fine-tuning. Rejected.

---

## R4. Bounded ReAct Loop Guardrails, Budget Tracking, and `manual-kb` Fallback

**Decision**: Implement `AutonomousPipeline` in `grass_agent/autonomous.py` with a hard per-attempt tool-call ceiling (`max_tool_calls`, default `6`, bounded `1..12`), canonical duplicate tool-call rejection, cumulative manual-card budget enforcement (`45%` of `num_ctx`), and a clean zero-tier-charge fallback to `manual-kb` synthesis if the loop exhausts turns or stalls without emitting Python code.

**Guardrail rules**:
1. **Zero Upfront Cards on Attempt 1 (Clarification Q1)**: Attempt 1 starts with the system prompt (`AUTONOMOUS_SYSTEM_PROMPT`), the task prompt, the `### Available Dataset Maps` inventory block, and the four read-only tool definitions. No upfront top-k manual cards are injected so the model is not anchored to an initial retrieval guess.
2. **Duplicate Tool-Call Rejection**: Canonicalize each tool call as `(tool_name, json.dumps(normalized_args, sort_keys=True))`. If a call key already appeared in the current attempt, do **not** re-execute the tool; increment `duplicate_tool_calls`, record a trace entry with `status="duplicate"`, and append a tool observation: `"Duplicate tool call rejected: <tool>(<args>) was already executed in turn <k>. Use the earlier observation above or emit the final executable Python script now."` Two consecutive duplicate calls immediately force the final synthesis turn.
3. **Cumulative Manual & Context Budget**:
   - Track all `ToolDoc` records requested via `get_manual_card` across turns, deduplicating by module name.
   - Render requested cards through `render_manual_cards(requested_records, budget=manual_budget, num_ctx=num_ctx, alternatives=...)` so cumulative manual cards never exceed `manual_context_tokens` (45% of `num_ctx`, e.g., 3,686 tokens at 8K) and never silently truncate mandatory sections (API signature, flags, closed enums).
   - Also track cumulative message tokens against `num_ctx`; if adding another tool turn would exceed `0.85 * num_ctx`, close tool calling and transition immediately to the final synthesis turn.
4. **Ceiling & Final Synthesis Turn**:
   - When `tool_call_count == max_tool_calls` (or after two consecutive duplicates / budget saturation) and the model has not yet emitted Python code, issue one final tool-free synthesis turn (`tools=None`) instructing the model to emit the complete executable `grass.tools` Python script now using the gathered observations.
5. **Clean Fallback to `manual-kb`**:
   - If the model still emits no parseable non-empty Python code after the final synthesis turn (or if tool calling raises an unrecoverable provider/parse error), fall back cleanly to `manual-kb` single-shot synthesis (`generator._generate_manual_kb`), seeding the fallback prompt with any `ManualCard`s and `describe_vector`/`describe_raster` layer metadata already gathered during the loop (supplemented by top-k retrieval if no cards were fetched).
   - Set `autonomous_fallback = True`, record `fallback_reason`, and charge **zero** static or runtime repair tiers (Attempt 1 remains the free `initial` candidate).

**Rationale**:
- Prevents infinite tool loops and context overflow on 7B/14B/32B models while guaranteeing that every case still produces an executable candidate on Attempt 1 without wasting a repair tier.

---

## R5. Single-Shot `Healer` Integration with Preserved ReAct Evidence (Clarification Q2)

**Decision**: Attempt 1 runs the multi-turn ReAct loop in `AutonomousPipeline`. When Attempt 1 fails static validation or runtime execution, Attempt 2+ uses the existing deterministic single-shot `Healer` escalation ladder (same-tool manual card → parameter/option pivot → tool swap from `TOOL_FAMILIES`) without re-entering the multi-turn ReAct loop, while passing all layer metadata summaries (`describe_vector` / `describe_raster`) and `ManualCard`s gathered in Attempt 1 into `RepairContext`.

**Mechanics**:
- Add an optional `layer_metadata: str = ""` field to `RepairContext` in `grass_agent/healing.py` (defaulting to `""` so legacy/manual-kb/planned repair prompts are byte-for-byte unchanged when empty).
- When `layer_metadata` is non-empty, `RepairContext._feature_block()` renders a `### Inspected Layer Metadata (authoritative)` block alongside the `### Manual card (authoritative)` and `### Documented Alternatives` blocks.
- In `run_case()` (`benchmarks/run_gate2.py`), preserve `last_layer_metadata_block` and `last_manual_cards_text` from Attempt 1's `PipelineGenerationResult` and pass them into `healer.build_context(...)` on Attempt 2+.
- Detect documented tool swaps in `autonomous` mode by comparing tools executed in the final script against tools whose manual cards were inspected during the ReAct loop (or against the prior failing tool on repair turns) within the same `TOOL_FAMILIES` group.

**Rationale**:
- Keeps repair latency predictable and bounded (1 LLM call per repair attempt), reuses the battle-tested Gate 3 / Feature 004 `Healer` ladder and no-op detector, and ensures the repair model retains the exact raster storage type (`CELL`/`FCELL`/`DCELL`) and vector attribute column schema discovered in Attempt 1.

---

## R6. Token Accounting & Context-Overflow Invariant (Clarification Q3)

**Decision**: Split multi-turn token accounting on `Attempt` and `PipelineGenerationResult` so `prompt_tokens` and `completion_tokens` record the final code-emitting synthesis turn, while `react_prompt_tokens` and `react_completion_tokens` record the cumulative tokens of all pre-synthesis tool-calling turns.

**Rationale**:
- Mirrors Feature 004's `planned` mode convention (`prompt_tokens`/`completion_tokens` for synthesis, `planner_prompt_tokens`/`planner_completion_tokens` for planning).
- Preserves the exact invariant in `grass_agent/reporting.py` (`attempt.prompt_tokens > summary.num_ctx`) as a true single-window context-overflow check without false positives from summing multiple turns' prompt evaluations.
- Keeps total token cost transparent via `react_prompt_tokens` and `react_completion_tokens` in `case_result.json`, `attempt_N.trace.json`, and `run_summary.json`.

---

## R7. Additive Telemetry, Resume Isolation, and Four-Mode Ablation

**Decision**: Keep `case_result.json` at `schema_version: 1`. Append defaulted Feature 005 fields to `Attempt`, `ResumeKey`, and `RunSummary`; persist `attempt_N.trace.json` atomically via `write_atomic()`; update `check_invariants()` and `reporting.py` to support four pipeline modes (`legacy`, `manual-kb`, `planned`, `autonomous`).

**Key rules**:
- `ResumeKey.matches()` compares `pipeline`, `num_ctx`, `effective_manual_budget`, and (when `pipeline == "autonomous"`) `max_tool_calls`. Existing Gate 2, Gate 3, and Feature 004 `case_result.json` files lack `max_tool_calls` and deserialize with default `max_tool_calls = 6`, continuing to match their own modes cleanly.
- `check_invariants()` (`_check_pipeline_invariants` in `grass_agent/results.py`) accepts `run_pipeline in ("legacy", "manual-kb", "planned", "autonomous")` and enforces:
  - In `autonomous` mode: `tool_call_count == len(tool_calls)`, `0 <= tool_call_count <= max_tool_calls`, `react_turns >= 1` (when generated freshly without `--reuse-artifacts`), and `planned_tools == []`.
  - In `legacy`, `manual-kb`, and `planned` modes: `tool_call_count == 0`, `tool_calls == []`, `react_turns == 0`, `duplicate_tool_calls == 0`, and `autonomous_fallback is False`.
- `render_gate3_markdown()` and `render_pipeline_ablation()` include autonomous counters (`ReAct turns`, `Tool calls`, `Duplicate tool calls`, `Layer inspections`, `Autonomous fallbacks`, `Tool swaps`) so `--report-only --ablation-dirs` renders a four-row comparison across `legacy`, `manual-kb`, `planned`, and `autonomous`.

---

## R8. Zero-Regression Test Strategy Across 515 Existing Tests

**Decision**: Gate all new behavior behind `pipeline == "autonomous"` (or additive methods/fields with backward-compatible defaults). Verify that all 515 existing tests pass unmodified at every phase checkpoint.

**Test layers to add**:
1. `tests/test_autonomous_tools.py`: Unit tests for `search_modules`, `get_manual_card`, `describe_vector`, and `describe_raster` (including inventory gating for missing maps, `@PERMANENT` stripping, geometry-only vectors, caching, 15s timeout handling, and unknown module suggestions).
2. `tests/test_autonomous_react.py`: Unit tests for `AutonomousPipeline` and `OllamaProvider.chat_with_tools` (native `tool_calls`, structured-text JSON tool-call fallback, `--max-tool-calls` ceiling, duplicate tool-call rejection, two-consecutive-duplicate early synthesis, cumulative manual-card budget enforcement, turn-1 direct code emission, clean fallback to `manual-kb` with zero tier charge, and tool-swap detection).
3. `tests/test_autonomous_healing_reporting.py`: Integration tests for `Healer` `RepairContext` preservation of `layer_metadata` and `ManualCard`s on Attempt 2+, `Attempt`/`ResumeKey`/`RunSummary` serialization, `attempt_N.trace.json` persistence, `check_invariants` validation, four-mode Gate 3 ablation rendering, and socket-level offline audit during an `autonomous` case.
