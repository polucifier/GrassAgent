# Contract: Autonomous ReAct Loop, Guardrails, Fallback, and Repair (`grass_agent/autonomous.py`, `llm_provider.py`, `grass_agent/healing.py`)

**Date**: 2026-11-30 | **Plan**: [../plan.md](../plan.md) | **Data model**: [../data-model.md](../data-model.md)

Normative contract for `AutonomousPipeline` (`grass_agent/autonomous.py`), `OllamaProvider.chat_with_tools` (`llm_provider.py`), and `Healer` integration (`grass_agent/healing.py`).

## 1. Provider Tool-Calling Contract (`llm_provider.py`)

`OllamaProvider` exposes an additive method while preserving `chat()` and `chat_with_stats()` unchanged:

```python
@dataclass
class ToolCallRequest:
    name: str
    arguments: dict


def chat_with_tools(
    self,
    messages: list[dict],
    tools: list[dict] | None = None,
    options: dict | None = None,
) -> tuple[str, list[ToolCallRequest], dict[str, int]]:
```

### Resolution Order
1. **Native Ollama `tool_calls`**:
   - Calls `ollama_lib.chat(model=self.model, messages=messages, tools=tools, options=self._options(options))` when `tools` is non-empty (falling back cleanly to calling without `tools=` if a test double or older client signature raises `TypeError`).
   - Extracts `response.message.tool_calls` (supporting both object attributes `tc.function.name` / `tc.function.arguments` and dict payloads `tc["function"]["name"]` / `tc["function"]["arguments"]`). If `arguments` is a JSON string, decodes it to a `dict`.
2. **Deterministic Structured-Text Fallback**:
   - When `tools` is provided, native `tool_calls` is empty, and `content` does **not** already contain an executable `grass.tools` script (`from grass.tools import Tools`), `parse_text_tool_calls(content)` scans `content` for:
     - `<tool_call>\s*(\{.*?\})\s*</tool_call>` blocks
     - ```json\s*(\{.*?\})\s*``` fenced JSON blocks
     - Standalone JSON objects matching `{"name": "<tool>", "arguments": {...}}` or `{"tool": "<tool>", "args": {...}}` (or a JSON array of such objects).
   - Valid parsed calls return as `list[ToolCallRequest]`.
3. **Token Accounting**:
   - Returns `(content, tool_calls, stats)` where `stats = {"prompt_tokens": int, "completion_tokens": int}` is measured directly from `prompt_eval_count` and `eval_count` (0 when omitted by the service, never fabricated).
4. **Provider Request Timeout**:
   - Every `chat_with_tools()` turn applies the configured provider request timeout (`config.timeout`, default `120` seconds).
   - A timeout aborts that turn and surfaces a provider-timeout outcome to `AutonomousPipeline`, which MUST trigger the clean `manual-kb` fallback with `fallback_reason="provider_timeout"`.

---

## 2. Initial Prompt Seeding (Clarification Q1, FR-007)

Attempt 1 in `--pipeline autonomous` starts with **zero pre-injected manual cards**:

- **System message (`AUTONOMOUS_SYSTEM_PROMPT`)**:
  Extends `SYSTEM_PROMPT` with explicit ReAct instructions:
  1. Before writing code, use the read-only tools (`search_modules`, `get_manual_card`, `describe_vector`, `describe_raster`) to inspect dataset layer types/columns and fetch authoritative `ManualCard`s for the modules you plan to call.
  2. When a task involves raster reclassification, buffering, or attribute filtering, inspect the input map with `describe_raster` or `describe_vector` first to verify whether a raster is `CELL` vs. `FCELL`/`DCELL` or which vector attribute columns exist.
  3. Always call `get_manual_card` for a module before using its flags or closed-enum options; follow `NOTES` constraints and substitute documented alternatives (e.g., `r.recode` or `r.mapcalc` instead of `r.reclass` for floating-point `FCELL`/`DCELL` rasters, or `io.StringIO`/tempfile when a `rules` file parameter is required).
  4. Do not repeat identical tool calls. Once you have the required manual card(s) and layer metadata, stop calling tools and output ONLY the complete executable `grass.tools` Python script (no explanations, no markdown conversational text, no tool JSON).
- **Initial user message**:
  ```text
  ### Available Dataset Maps
  <inventory_block>

  Task: <request>

  Inspect any needed dataset layers or GRASS module manual cards using the provided tools, then generate the complete Python script:
  ```

---

## 3. Bounded ReAct Turn Loop and Guardrails

For each attempt 1 invocation in `AutonomousPipeline.generate(request, inventory_block="", inventory=None)`:

1. **Per-Attempt Tool-Call Ceiling (`max_tool_calls`, default `6`, range `1..12`)**:
   - Every tool request recorded in `tool_calls` increments `tool_call_count` and consumes the `max_tool_calls` budget, including both executed calls and rejected duplicate calls; therefore `tool_call_count == len(tool_calls)` always holds, and duplicates cannot extend the loop.
   - If a single assistant response requests multiple tool calls that would exceed `max_tool_calls`, only requests up to the remaining budget are recorded and processed; the loop then transitions to the Final Synthesis Turn.
2. **Duplicate Identical Tool-Call Rejection (FR-015)**:
   - Each call's canonical key is `(tool_name, json.dumps(normalized_args, sort_keys=True))`.
   - If `canonical_key` is already in `seen_calls` for this attempt:
     - Do **not** execute the underlying retriever or GRASS subprocess.
     - Increment `tool_call_count` and `duplicate_tool_calls`, and increment `consecutive_duplicates`.
     - Append a `ToolCallRecord` with `status="duplicate"` so `tool_call_count == len(tool_calls)` remains true.
     - Return observation: `"Duplicate tool call rejected: <tool>(<args>) was already called in turn <prev_turn>. Refer to the earlier result above or emit the final executable Python script now."`
     - If `consecutive_duplicates >= 2`, exit the tool loop immediately and trigger exactly one immediate tool-free Final Synthesis Turn. If that synthesis emits valid `grass.tools` code, keep `autonomous_fallback=False`; only if it fails to emit valid code, trigger the fallback with `fallback_reason="consecutive_duplicate_tool_calls"`.
   - Any non-duplicate tool call resets `consecutive_duplicates = 0`.
3. **Cumulative Manual & Context Budget Tracking (FR-016)**:
   - Manual cards fetched via `get_manual_card` share the global attempt documentation budget (`manual_context_tokens`, default `int(0.45 * num_ctx)`).
   - Repeated `get_manual_card` requests for different tools re-validate cumulative tokens via `render_manual_cards(collected_records, budget=manual_budget, num_ctx=num_ctx, alternatives=collected_alternatives)`.
   - If adding a new card would overflow `manual_budget` even after deterministic compaction, `get_manual_card` returns `status="budget_exceeded"` without dropping previously admitted mandatory sections, and the loop transitions to the Final Synthesis Turn.
   - If cumulative message token estimates plus the latest `prompt_tokens` exceed `int(0.85 * num_ctx)`, the loop closes tool calling and transitions to the Final Synthesis Turn so `prompt_tokens` never overflows `num_ctx`.
4. **Finite ReAct Turn Bound and No-Progress Detection (FR-014, FR-017)**:
   - Total LLM turns per attempt are capped at `max_react_turns = max_tool_calls + 2` (default `8`).
   - After **2 consecutive** empty, malformed, or otherwise unparsed non-tool responses, terminate the loop and trigger the clean `manual-kb` fallback with `fallback_reason="no_progress_stall"`.
   - If `max_react_turns` is reached without code emission, terminate the loop and trigger the clean `manual-kb` fallback with `fallback_reason="no_progress_stall"` rather than issuing another turn.
   - The no-progress counter resets on any valid tool request or valid code emission.
   - A provider request timeout on any turn triggers the clean `manual-kb` fallback with `fallback_reason="provider_timeout"`.
5. **Direct Code Emission During Any Turn**:
   - Whenever the assistant returns `tool_calls == []` and `extract_python_code(content)` yields non-empty code containing `grass.tools` or `Tools`, the loop terminates immediately:
     - The turn's `prompt_tokens` and `completion_tokens` become `PipelineGenerationResult.prompt_tokens` and `completion_tokens` (Clarification Q3).
     - All earlier tool-calling turns' tokens are summed in `react_prompt_tokens` and `react_completion_tokens`.
6. **Final Synthesis Turn**:
   - When the tool loop ends without final code because `tool_call_count == max_tool_calls`, `consecutive_duplicates >= 2`, or the budget is reached, append a user synthesis prompt and invoke `provider.chat_with_stats(messages, options=...)` with `tools=None`:
     ```text
     Tool-query phase complete. Using the layer metadata and manual cards gathered above, output ONLY the complete executable Python script using grass.tools:
     ```
   - This synthesis turn's `prompt_tokens` and `completion_tokens` are recorded in `PipelineGenerationResult.prompt_tokens` and `completion_tokens`, while all preceding turns are summed in `react_prompt_tokens` and `react_completion_tokens`.

---

## 4. Clean Fallback to `manual-kb` (FR-017)

If the Final Synthesis Turn still produces empty code, code that fails `validate_syntax()`, or if the provider fails during tool calling:
1. Invoke `manual-kb` fallback synthesis (`generator._generate_manual_kb` or an equivalent synthesis pass that includes any `ManualCard`s and `layer_metadata_block` already gathered during the ReAct turns, supplemented by top-k `retriever.retrieve()` cards if `collected_records` is empty).
2. Trigger this fallback immediately after two consecutive empty, malformed, or unparsed non-tool responses (`"no_progress_stall"`), after `max_react_turns` without code emission (`"no_progress_stall"`), or on a provider request timeout (`"provider_timeout"`).
3. Set `autonomous_fallback = True` and `fallback_reason` to the applicable reason: `"max_tool_calls_exhausted_without_code"`, `"consecutive_duplicate_tool_calls"`, `"no_progress_stall"`, `"provider_timeout"`, `"empty_or_invalid_synthesis"`, or `"provider_tool_error"`. Use `"consecutive_duplicate_tool_calls"` only when the one forced tool-free synthesis turn also fails to emit valid code.
4. Preserve all recorded `tool_calls`, `react_turns`, `duplicate_tool_calls`, `inspected_maps`, `react_prompt_tokens`, and `react_completion_tokens` on the returned `PipelineGenerationResult` so telemetry reflects what happened before fallback.
5. **Zero Tier Charge**: Because fallback occurs inside Attempt 1 generation before a candidate is evaluated, it consumes **zero** static or runtime repair budget tiers.

---

## 5. Single-Shot `Healer` Integration on Attempt 2+ (Clarification Q2, FR-019)

When Attempt 1 in `--pipeline autonomous` fails static validation or runtime execution:
1. Attempt 2+ **never** re-enters the multi-turn ReAct loop (`attempt.react_turns == 0`, `attempt.tool_call_count == 0` on repair attempts).
2. `run_case()` passes Attempt 1's `layer_metadata_block` (all `describe_vector` and `describe_raster` observations gathered in Attempt 1) and manual cards into `healer.build_context(..., layer_metadata=last_layer_metadata_block)`.
3. `Healer` executes the deterministic Feature 004 repair escalation ladder:
   - **Rung 1**: Same-tool `ManualCard` + exact underlying `ERROR:` and `Legal range:` excerpt + Attempt 1 `layer_metadata`.
   - **Rung 2**: Parameter/option pivot (`pivot=True`, full parameter table with module flags and closed enums) + Attempt 1 `layer_metadata`.
   - **Rung 3**: Tool swap using `TOOL_FAMILIES` alternatives (`healer.tool_swap_candidates(failing_tool)`), explicitly excluding the failed tool.
4. Every repair candidate is checked against `NoOpIndex` (SHA-256 byte and AST digests) before execution and charges its producing tier (`static` or `runtime`). Total candidates per case never exceed `1 + static_limit + runtime_limit`.
