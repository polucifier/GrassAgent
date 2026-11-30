import json
import re
from dataclasses import dataclass

import ollama as ollama_lib

from config import GenerationConfig

# Generation cap for the Gate 2 harness. A correct GRASS script is well under
# 100 lines; 1024 tokens is generous. Without a cap a small local model can
# degenerate into an unbounded repeat loop -- observed at 19,579 generated
# tokens for a 15-line script -- which stalls the suite indefinitely. The
# execution timeout does not help: the model never reaches execution.
DEFAULT_NUM_PREDICT = 1024


@dataclass
class ToolCallRequest:
    """One structured tool call requested by the model."""

    name: str
    arguments: dict


def _get(value, key, default=None):
    """Read a field from either an object attribute or a mapping."""
    if value is None:
        return default
    if isinstance(value, dict):
        return value.get(key, default)
    return getattr(value, key, default)


def _coerce_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            decoded = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return decoded if isinstance(decoded, dict) else {}
    return {}


def _normalise_call(value) -> list[ToolCallRequest]:
    """Normalise one native/text payload into zero or more ToolCallRequests."""
    if isinstance(value, list):
        calls: list[ToolCallRequest] = []
        for entry in value:
            calls.extend(_normalise_call(entry))
        return calls
    if not isinstance(value, dict):
        return []

    # OpenAI/Ollama native shape: {"function": {"name": ..., "arguments": ...}}
    function = value.get("function")
    if isinstance(function, dict):
        name = str(function.get("name", "") or "").strip()
        if not name:
            return []
        arguments = _coerce_arguments(
            function.get("arguments", function.get("args", {}))
        )
        return [ToolCallRequest(name=name, arguments=arguments)]

    name = str(value.get("name", "") or value.get("tool", "") or "").strip()
    if not name:
        return []
    arguments = _coerce_arguments(
        value.get("arguments", value.get("args", {}))
    )
    return [ToolCallRequest(name=name, arguments=arguments)]


def _extract_json_values(text: str) -> list:
    """Extract every top-level JSON object/array embedded in ``text``."""
    decoder = json.JSONDecoder()
    values: list = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char not in "{[":
            index += 1
            continue
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            index += 1
            continue
        values.append(value)
        index = max(end, index + 1)
    return values


def parse_text_tool_calls(content: str) -> list[ToolCallRequest]:
    """Deterministically extract structured tool calls from assistant text.

    Supports the shapes emitted by local ``qwen2.5-coder`` templates and test
    doubles: ``<tool_call>{...}</tool_call>``, ``〔{...}〕`` blocks, fenced
    ``json`` blocks, and standalone/array JSON objects using either
    ``{"name": ..., "arguments": ...}`` or ``{"tool": ..., "args": ...}``.
    """
    if not content or not content.strip():
        return []

    blocks: list[str] = []
    blocks.extend(
        re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", content, re.DOTALL)
    )
    blocks.extend(re.findall(r"〔\s*(.*?)\s*〕", content, re.DOTALL))
    blocks.extend(re.findall(r"```json\s*(.*?)```", content, re.DOTALL | re.IGNORECASE))

    candidates: list = []
    for block in blocks:
        try:
            candidates.append(json.loads(block.strip()))
        except (TypeError, ValueError):
            candidates.extend(_extract_json_values(block))
    if not candidates:
        candidates.extend(_extract_json_values(content))

    calls: list[ToolCallRequest] = []
    for candidate in candidates:
        calls.extend(_normalise_call(candidate))
    return calls


def _native_tool_calls(message) -> list[ToolCallRequest]:
    raw_calls = _get(message, "tool_calls", None) or []
    calls: list[ToolCallRequest] = []
    for entry in raw_calls:
        function = _get(entry, "function", None)
        name = str(_get(function, "name", "") or "").strip()
        if not name:
            # Some doubles use a flat {"name": ..., "arguments": ...} shape.
            name = str(_get(entry, "name", "") or "").strip()
            arguments_raw = _get(entry, "arguments", _get(entry, "args", {}))
        else:
            arguments_raw = _get(function, "arguments", _get(function, "args", {}))
        if not name:
            continue
        calls.append(
            ToolCallRequest(name=name, arguments=_coerce_arguments(arguments_raw))
        )
    return calls


class OllamaProvider:

    def __init__(self, config: GenerationConfig, default_options: dict | None = None):
        self.model = config.model
        self.embedding_model = config.embedding_model
        self.base_url = config.ollama_base_url
        # Merged into any request that does not pass explicit options. Left as
        # None by the Gate 1 caller, so run_gate1.py behaviour is unchanged.
        self.default_options = default_options
        # Stats from the most recent call. Recorded as a side effect because
        # GrassCodeGenerator.generate() returns only the code, so re-issuing the
        # request just to read the counters would double inference cost.
        self.last_stats: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0}

    def _options(self, options: dict | None) -> dict | None:
        if self.default_options is None:
            return options
        merged = dict(self.default_options)
        if options:
            merged.update(options)
        return merged

    def chat(self, messages: list[dict], options: dict | None = None) -> str:
        response = ollama_lib.chat(
            model=self.model, messages=messages, options=self._options(options)
        )
        self._record(response)
        return _get(response, "message", None) and (
            _get(_get(response, "message"), "content", "") or ""
        ) or ""

    def chat_with_stats(self, messages: list[dict], options: dict | None = None) -> tuple[str, dict[str, int]]:
        """Chat and return the local service's own token counters alongside the text.

        Added for Gate 2 so per-attempt token accounting is measured rather than
        estimated (FR-018, SC-008). Additive: the Gate 1 call site in
        code_generator.py keeps working unchanged.

        Returns (text, stats) where stats carries `prompt_tokens` and
        `completion_tokens`. Both are 0 when the service omits the counters --
        never estimated, so a run's token totals cannot silently overstate cost.
        """
        response = ollama_lib.chat(
            model=self.model, messages=messages, options=self._options(options)
        )
        stats = self._record(response)
        return _get(_get(response, "message"), "content", "") or "", stats

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
    ) -> tuple[str, list[ToolCallRequest], dict[str, int]]:
        """One tool-aware chat turn with a deterministic text fallback.

        Resolution order (contracts/react-loop.md §1):
        1. Native ``response.message.tool_calls`` (object or dict payloads).
        2. When ``tools`` is provided and native calls are empty, parse
           structured JSON tool calls out of the assistant text -- unless the
           text already contains an executable ``grass.tools`` script.
        3. Token stats are measured from ``prompt_eval_count`` / ``eval_count``
           and are 0 when the service omits them, never fabricated.

        An older client or test double that rejects ``tools=`` with
        ``TypeError`` is retried without it, using the text parser.
        """
        try:
            if tools:
                response = ollama_lib.chat(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    options=self._options(options),
                )
            else:
                response = ollama_lib.chat(
                    model=self.model,
                    messages=messages,
                    options=self._options(options),
                )
        except TypeError:
            # Older client signatures (and simple doubles) do not accept
            # ``tools=``; retry cleanly and rely on the text fallback parser.
            response = ollama_lib.chat(
                model=self.model, messages=messages, options=self._options(options)
            )

        stats = self._record(response)
        message = _get(response, "message", None)
        content = _get(message, "content", "") or ""
        calls = _native_tool_calls(message)
        if not calls and tools and not _contains_grass_tools_script(content):
            calls = parse_text_tool_calls(content)
        return content, calls, stats

    def _record(self, response) -> dict[str, int]:
        stats = {
            "prompt_tokens": int(
                _get(response, "prompt_eval_count", 0) or 0
            ),
            "completion_tokens": int(_get(response, "eval_count", 0) or 0),
        }
        self.last_stats = stats
        return stats

    def generate_embeddings(self, text: str) -> list[float]:
        response = ollama_lib.embeddings(model=self.embedding_model, prompt=text)
        return response["embedding"]


def _contains_grass_tools_script(content: str) -> bool:
    return "from grass.tools import Tools" in (content or "")
