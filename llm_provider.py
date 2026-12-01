import json
import os
import re
import socket
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from urllib.parse import urlsplit

import ollama as ollama_lib

from config import GenerationConfig

# Generation cap for the Gate 2 harness. A correct GRASS script is well under
# 100 lines; 1024 tokens is generous. Without a cap a small local model can
# degenerate into an unbounded repeat loop -- observed at 19,579 generated
# tokens for a 15-line script -- which stalls the suite indefinitely. The
# execution timeout does not help: the model never reaches execution.
DEFAULT_NUM_PREDICT = 1024

# Remote reasoning models spend part of the completion budget on hidden
# reasoning tokens. 1024 is enough for a local coder model's final script but
# routinely truncates a remote reasoning model before it emits any code. 8192
# covers the observed benchmark cases without approaching the provider limit.
DEFAULT_REMOTE_MAX_TOKENS = 8192


@dataclass
class ToolCallRequest:
    """One structured tool call requested by the model.

    ``id`` is populated by OpenAI-compatible providers because their protocol
    requires the assistant ``tool_calls[].id`` to be echoed by the following
    ``tool`` message. Ollama leaves it empty and keeps the historical shape.
    """

    name: str
    arguments: dict
    id: str = ""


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
        call_id = str(_get(entry, "id", "") or "").strip()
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
            ToolCallRequest(
                name=name,
                arguments=_coerce_arguments(arguments_raw),
                id=call_id,
            )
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


class _SameHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Permit redirects only while they stay on the configured host."""

    def __init__(self, allowed_host: str):
        super().__init__()
        self.allowed_host = (allowed_host or "").casefold()

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        from urllib.parse import urljoin

        target = urlsplit(urljoin(req.full_url, newurl)).hostname or ""
        if target.casefold() != self.allowed_host:
            raise urllib.error.HTTPError(
                req.full_url,
                code,
                f"cross-host redirect blocked: {newurl}",
                headers,
                fp,
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class OpenAICompatProvider:
    """OpenAI-compatible chat provider with a local embedding delegate.

    Only ``<base_url>/chat/completions`` is contacted. The configured host is
    pinned and cross-host redirects are rejected, so the remote opt-in stays
    scoped to the one endpoint named on the command line. Embeddings continue
    to come from local Ollama because the knowledge-base vectors were built
    with ``nomic-embed-text``; using a remote embedding model would require a
    full re-index.
    """

    def __init__(
        self,
        config: GenerationConfig,
        default_options: dict | None = None,
        embedding_provider=None,
    ):
        self.model = config.model
        self.embedding_model = config.embedding_model
        self.base_url = (getattr(config, "base_url", None) or "").strip().rstrip("/")
        self.api_key_env = getattr(config, "api_key_env", "OPENCODE_API_KEY")
        self.timeout = float(getattr(config, "provider_timeout_s", 120))
        # OpenCode Go routes requests by session and asks for a stable value
        # per conversation. One provider instance is one harness run.
        self.session_id = os.environ.get(
            "GRASS_PROVIDER_SESSION", f"grass-agent-{uuid.uuid4().hex}"
        )
        self.default_options = default_options
        self.last_stats: dict[str, int] = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        self._validate_base_url()
        self._embedding_provider = embedding_provider or OllamaProvider(config)
        self._opener = urllib.request.build_opener(
            _SameHostRedirectHandler(self._host)
        )

    def _validate_base_url(self) -> None:
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError(
                "OpenAICompatProvider requires an absolute http(s) base_url"
            )
        self._host = parsed.hostname
        self._endpoint = f"{self.base_url}/chat/completions"

    def _api_key(self) -> str:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"{self.api_key_env} is not set; it is required by "
                "--provider openai-compat"
            )
        return key

    def _payload_options(self, options: dict | None) -> dict:
        merged = dict(self.default_options or {})
        if options:
            merged.update(options)
        # Ollama's generation cap maps onto OpenAI's ``max_tokens``.
        if "num_predict" in merged and "max_tokens" not in merged:
            merged["max_tokens"] = merged.pop("num_predict")
        return merged

    @staticmethod
    def _prepare_messages(messages: list[dict]) -> list[dict]:
        """Normalise history into the OpenAI tool-message shape."""
        prepared: list[dict] = []
        pending_ids: list[str] = []
        for original in messages or []:
            message = dict(original)
            role = message.get("role")
            if role == "assistant":
                if message.get("content") is None:
                    message["content"] = ""
                tool_calls = message.get("tool_calls") or []
                if tool_calls:
                    pending_ids = [
                        str(_get(call, "id", "") or "") for call in tool_calls
                    ]
            elif role == "tool":
                # OpenAI rejects an extra ``name`` on a tool message and
                # requires the id of the assistant call it answers.
                message.pop("name", None)
                if not message.get("tool_call_id"):
                    message["tool_call_id"] = (
                        pending_ids.pop(0) if pending_ids else "call_unknown"
                    )
            prepared.append(message)
        return prepared

    def _post(self, payload: dict) -> dict:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "grass-agent/1.0",
            "x-opencode-session": self.session_id,
            "Authorization": f"Bearer {self._api_key()}",
        }
        request = urllib.request.Request(
            self._endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:500]
            except Exception:  # noqa: BLE001 - diagnostics are best effort
                detail = str(exc)
            raise RuntimeError(
                f"OpenAI-compatible request failed ({exc.code}): {detail}"
            ) from exc
        except (socket.timeout, TimeoutError) as exc:
            raise TimeoutError(
                f"OpenAI-compatible request timed out after {self.timeout}s"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise TimeoutError(
                    f"OpenAI-compatible request timed out after {self.timeout}s"
                ) from exc
            raise RuntimeError(f"OpenAI-compatible request failed: {exc}") from exc

        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(
                "OpenAI-compatible endpoint returned non-JSON content"
            ) from exc
        if not isinstance(data, dict):
            raise RuntimeError("OpenAI-compatible endpoint returned an invalid body")
        if data.get("error"):
            raise RuntimeError(f"OpenAI-compatible endpoint error: {data['error']}")
        return data

    def _record(self, data: dict) -> dict[str, int]:
        usage = data.get("usage") or {}
        stats = {
            "prompt_tokens": int(_get(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(_get(usage, "completion_tokens", 0) or 0),
        }
        self.last_stats = stats
        return stats

    def _message(self, data: dict):
        choices = data.get("choices") or []
        if not choices:
            return {}, ""
        message = _get(choices[0], "message", None) or {}
        content = _get(message, "content", "") or ""
        if isinstance(content, list):
            # Some compatible servers return content parts instead of a string.
            content = "".join(
                str(_get(part, "text", "") or "")
                for part in content
                if isinstance(part, (dict,))
            )
        return message, str(content or "")

    def chat(self, messages: list[dict], options: dict | None = None) -> str:
        payload = {
            "model": self.model,
            "messages": self._prepare_messages(messages),
        }
        payload.update(self._payload_options(options))
        data = self._post(payload)
        self._record(data)
        _, content = self._message(data)
        return content

    def generate(self, messages: list[dict], options: dict | None = None) -> str:
        """Alias kept for provider-neutral callers."""
        return self.chat(messages, options=options)

    def chat_with_stats(
        self, messages: list[dict], options: dict | None = None
    ) -> tuple[str, dict[str, int]]:
        payload = {
            "model": self.model,
            "messages": self._prepare_messages(messages),
        }
        payload.update(self._payload_options(options))
        data = self._post(payload)
        stats = self._record(data)
        _, content = self._message(data)
        return content, stats

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict] | None = None,
        options: dict | None = None,
    ) -> tuple[str, list[ToolCallRequest], dict[str, int]]:
        payload = {
            "model": self.model,
            "messages": self._prepare_messages(messages),
        }
        if tools:
            payload["tools"] = tools
        payload.update(self._payload_options(options))
        data = self._post(payload)
        stats = self._record(data)
        message, content = self._message(data)

        calls = _native_tool_calls(message)
        for index, call in enumerate(calls):
            if not call.id:
                call.id = f"call_{index + 1}"
        if not calls and tools and not _contains_grass_tools_script(content):
            calls = parse_text_tool_calls(content)
            for index, call in enumerate(calls):
                call.id = call.id or f"call_{index + 1}"
        return content, calls, stats

    def generate_embeddings(self, text: str) -> list[float]:
        return self._embedding_provider.generate_embeddings(text)


def build_provider(
    config: GenerationConfig, default_options: dict | None = None
):
    """Construct the configured chat provider.

    ``ollama`` remains the default and unchanged. ``openai-compat`` routes
    only chat/tool calls to the configured host while retaining local
    embeddings.
    """
    provider = getattr(config, "provider", "ollama") or "ollama"
    if provider == "openai-compat":
        return OpenAICompatProvider(config, default_options=default_options)
    if provider == "ollama":
        return OllamaProvider(config, default_options=default_options)
    raise ValueError(f"unsupported provider: {provider!r}")


def _contains_grass_tools_script(content: str) -> bool:
    return "from grass.tools import Tools" in (content or "")
