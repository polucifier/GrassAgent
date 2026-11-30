"""Feature 005 configuration and provider tool-calling contracts.

T006 pins the CLI/configuration validation rules for ``--pipeline autonomous``.
T007 pins the additive ``OllamaProvider.chat_with_tools`` interface and its
deterministic structured-text fallback parser.
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from benchmarks import run_gate2
from config import GenerationConfig
from grass_agent.config import ExecutionConfig
from llm_provider import OllamaProvider, ToolCallRequest, parse_text_tool_calls


# --------------------------------------------------------------------------
# T006 — configuration validation
# --------------------------------------------------------------------------


def _resolved(*argv):
    return run_gate2.resolve_config(run_gate2.build_parser().parse_args(list(argv)))


def test_autonomous_is_a_valid_pipeline_and_strict_by_default():
    config = ExecutionConfig(pipeline="autonomous")
    assert config.config_errors() == []
    assert config.effective_strict_options() is True
    assert GenerationConfig(pipeline="autonomous").effective_strict_options() is True


def test_manual_kb_is_the_default_active_pipeline():
    config = _resolved()
    assert config.pipeline == "manual-kb"
    assert config.config_errors() == []
    assert config.effective_strict_options() is True
    assert GenerationConfig().effective_strict_options() is True


def test_legacy_is_rejected_as_an_active_pipeline():
    config = _resolved("--pipeline", "legacy")
    assert config.config_errors()


@pytest.mark.parametrize("value", ["0", "13", "-1"])
def test_out_of_range_max_tool_calls_exits_2(value):
    assert run_gate2.main(["--pipeline", "autonomous", "--max-tool-calls", value]) == 2


def test_max_tool_calls_bounds_are_accepted():
    assert _resolved("--pipeline", "autonomous", "--max-tool-calls", "1").config_errors() == []
    assert _resolved("--pipeline", "autonomous", "--max-tool-calls", "12").config_errors() == []
    assert _resolved("--pipeline", "autonomous").max_tool_calls == 6


def test_tool_timeout_must_be_positive():
    assert ExecutionConfig(tool_timeout_s=0).config_errors()
    assert ExecutionConfig(tool_timeout_s=-5).config_errors()
    assert ExecutionConfig(tool_timeout_s=15).config_errors() == []


def test_strict_options_flag_is_gone():
    with pytest.raises(SystemExit):
        run_gate2.build_parser().parse_args(["--strict-options"])


def test_autonomous_accepts_and_ignores_planner_model():
    config = _resolved(
        "--pipeline", "autonomous", "--planner-model", "not-approved:1b"
    )
    assert config.config_errors() == []


def test_autonomous_environment_variables_are_read(monkeypatch):
    monkeypatch.setenv("GRASS_MAX_TOOL_CALLS", "9")
    monkeypatch.setenv("GRASS_TOOL_TIMEOUT", "20")
    monkeypatch.delenv("GRASS_PIPELINE", raising=False)
    config = ExecutionConfig.from_env(pipeline="autonomous")
    assert config.max_tool_calls == 9
    assert config.tool_timeout_s == 20
    assert config.config_errors() == []


# --------------------------------------------------------------------------
# T007 — provider tool calling
# --------------------------------------------------------------------------


def _response(content="", tool_calls=None, prompt=5, completion=7):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, tool_calls=tool_calls or []),
        prompt_eval_count=prompt,
        eval_count=completion,
    )


def _fake_chat(monkeypatch, response, record=None, reject_tools=False):
    import llm_provider

    def chat(**kwargs):
        if record is not None:
            record.append(kwargs)
        if reject_tools and "tools" in kwargs:
            raise TypeError("chat() got an unexpected keyword argument 'tools'")
        return response

    monkeypatch.setattr(llm_provider.ollama_lib, "chat", chat)


def _provider() -> OllamaProvider:
    return OllamaProvider(GenerationConfig())


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "describe_raster",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]


def test_native_tool_calls_are_extracted_from_object_attributes(monkeypatch):
    call = SimpleNamespace(
        function=SimpleNamespace(
            name="describe_raster", arguments='{"map_name": "elevation"}'
        )
    )
    _fake_chat(monkeypatch, _response("", [call]))

    content, calls, stats = _provider().chat_with_tools(
        [{"role": "user", "content": "inspect"}], tools=TOOLS
    )

    assert content == ""
    assert calls == [
        ToolCallRequest(name="describe_raster", arguments={"map_name": "elevation"})
    ]
    assert stats == {"prompt_tokens": 5, "completion_tokens": 7}


def test_native_tool_calls_are_extracted_from_dict_payloads(monkeypatch):
    import llm_provider

    payload = {
        "message": {
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "search_modules",
                        "arguments": json.dumps({"query": "slope", "limit": 4}),
                    }
                }
            ],
        },
        "prompt_eval_count": 3,
        "eval_count": 2,
    }
    monkeypatch.setattr(llm_provider.ollama_lib, "chat", lambda **kwargs: payload)

    _, calls, stats = _provider().chat_with_tools(
        [{"role": "user", "content": "search"}], tools=TOOLS
    )

    assert calls == [
        ToolCallRequest(name="search_modules", arguments={"query": "slope", "limit": 4})
    ]
    assert stats == {"prompt_tokens": 3, "completion_tokens": 2}


def test_parse_text_tool_calls_supports_all_documented_shapes():
    shapes = [
        '<tool_call>{"name": "describe_vector", "arguments": {"map_name": "roads"}}</tool_call>',
        '〔{"tool": "describe_vector", "args": {"map_name": "roads"}}〕',
        '```json\n{"name": "describe_vector", "arguments": {"map_name": "roads"}}\n```',
        'Some prose\n{"name": "describe_vector", "arguments": {"map_name": "roads"}}\nDone.',
    ]
    for text in shapes:
        calls = parse_text_tool_calls(text)
        assert calls == [
            ToolCallRequest(name="describe_vector", arguments={"map_name": "roads"})
        ], text


def test_parse_text_tool_calls_accepts_a_json_array():
    text = (
        '[{"name": "search_modules", "arguments": {"query": "slope"}}, '
        '{"tool": "get_manual_card", "args": {"module_name": "r.recode"}}]'
    )
    calls = parse_text_tool_calls(text)
    assert [call.name for call in calls] == ["search_modules", "get_manual_card"]


def test_text_fallback_is_used_when_native_calls_are_absent(monkeypatch):
    content = '〔{"name": "get_manual_card", "args": {"module_name": "r.recode"}}〕'
    _fake_chat(monkeypatch, _response(content))

    _, calls, _ = _provider().chat_with_tools(
        [{"role": "user", "content": "inspect"}], tools=TOOLS
    )

    assert calls == [
        ToolCallRequest(name="get_manual_card", arguments={"module_name": "r.recode"})
    ]


def test_python_scripts_are_not_misread_as_tool_calls(monkeypatch):
    script = (
        "from grass.tools import Tools\n"
        'tools = Tools()\ntools.r_info(map="elevation")\n'
        'note = {"name": "not_a_tool", "arguments": {}}\n'
    )
    _fake_chat(monkeypatch, _response(script))

    _, calls, _ = _provider().chat_with_tools(
        [{"role": "user", "content": "generate"}], tools=TOOLS
    )

    assert calls == []


def test_type_error_on_tools_retries_without_tools(monkeypatch):
    record: list[dict] = []
    content = '<tool_call>{"name": "search_modules", "arguments": {"query": "slope"}}</tool_call>'
    _fake_chat(monkeypatch, _response(content), record=record, reject_tools=True)

    _, calls, _ = _provider().chat_with_tools(
        [{"role": "user", "content": "search"}], tools=TOOLS
    )

    assert len(record) == 2
    assert "tools" in record[0]
    assert "tools" not in record[1]
    assert calls[0].name == "search_modules"


def test_token_stats_are_zero_when_the_service_omits_them(monkeypatch):
    response = SimpleNamespace(
        message=SimpleNamespace(content="", tool_calls=[]),
    )
    _fake_chat(monkeypatch, response)

    _, _, stats = _provider().chat_with_tools([{"role": "user", "content": "x"}])

    assert stats == {"prompt_tokens": 0, "completion_tokens": 0}


def test_existing_provider_signatures_are_unchanged():
    assert list(inspect.signature(OllamaProvider.chat).parameters) == [
        "self",
        "messages",
        "options",
    ]
    assert list(inspect.signature(OllamaProvider.chat_with_stats).parameters) == [
        "self",
        "messages",
        "options",
    ]


# --------------------------------------------------------------------------
# T016 — AutonomousPipeline Attempt-1 loop
# --------------------------------------------------------------------------

from grass_agent.autonomous import AutonomousPipeline  # noqa: E402
from grass_agent.inventory import MapInventory  # noqa: E402
from rag_retriever import ToolDoc  # noqa: E402

SCRIPT = 'from grass.tools import Tools\ntools = Tools()\ntools.r_info(map="elevation")\n'
SCRIPT_2 = (
    "from grass.tools import Tools\n"
    "tools = Tools()\n"
    'tools.r_recode(input="slope", output="classes", rules="rules.txt")\n'
)


class PipelineProvider:
    def __init__(self, tool_responses=(), synthesis_responses=()):
        self.tool_responses = list(tool_responses)
        self.synthesis_responses = list(synthesis_responses)
        self.messages = []
        self.synthesis_messages = []
        self.last_stats = {"prompt_tokens": 0, "completion_tokens": 0}

    def _stats(self, prompt, completion):
        stats = {"prompt_tokens": prompt, "completion_tokens": completion}
        self.last_stats = stats
        return stats

    def chat_with_tools(self, messages, tools=None, options=None):
        self.messages.append(messages)
        if self.tool_responses:
            content, calls, (prompt, completion) = self.tool_responses.pop(0)
        else:
            content, calls, (prompt, completion) = "", [], (1, 1)
        return content, calls, self._stats(prompt, completion)

    def chat_with_stats(self, messages, options=None):
        self.synthesis_messages.append(messages)
        if self.synthesis_responses:
            content, (prompt, completion) = self.synthesis_responses.pop(0)
        else:
            content, (prompt, completion) = SCRIPT, (2, 2)
        return content, self._stats(prompt, completion)

    def chat(self, messages, options=None):
        return self.chat_with_stats(messages)[0]

    def generate_embeddings(self, text):
        return [0.1, 0.2]


class PipelineRetriever:
    def __init__(self):
        self.doc = ToolDoc(
            name="r.recode",
            category="r",
            description="Recodes categorical raster maps.",
            signature="grass.tools.Tools.r_recode(input, output, rules)",
            example="",
            params={
                "input": {"type": "str", "required": True},
                "output": {"type": "str", "required": True},
                "rules": {"type": "str", "required": True},
            },
            similarity=1.0,
        )
        self.retrieve_calls = 0

    def get_tool(self, name):
        return self.doc if name == self.doc.name else None

    def get_manual(self, name):
        return self.get_tool(name)

    def retrieve(self, query, query_embedding, k=5):
        self.retrieve_calls += 1
        return [self.doc]


def _pipeline(provider, retriever=None, **overrides):
    config = GenerationConfig(
        pipeline="autonomous",
        num_ctx=8192,
        max_tool_calls=overrides.pop("max_tool_calls", 6),
    )
    inventory = overrides.pop(
        "inventory",
        MapInventory(rasters=("elevation", "slope"), vectors=("roads",)),
    )
    return AutonomousPipeline(
        provider=provider,
        retriever=retriever or PipelineRetriever(),
        config=config,
        inventory=inventory,
        **overrides,
    )


def test_attempt1_starts_with_zero_preinjected_manual_cards():
    provider = PipelineProvider(synthesis_responses=[(SCRIPT, (3, 4))])
    pipeline = _pipeline(provider)

    pipeline.generate("Inspect and generate.")

    user_message = provider.messages[0][1]["content"]
    assert "### Available Dataset Maps" in user_message
    assert "Task: Inspect and generate." in user_message
    assert "### r.recode" not in user_message
    assert "Manual card (authoritative)" not in user_message


def test_turn1_direct_code_is_accepted_without_tools():
    provider = PipelineProvider(
        tool_responses=[(SCRIPT, [], (5, 6))],
    )
    result = _pipeline(provider).generate("Generate directly.")

    assert result.code == SCRIPT.strip()
    assert result.react_turns == 1
    assert result.tool_call_count == 0
    assert result.tool_calls == []
    assert result.autonomous_fallback is False
    assert result.prompt_tokens == 5
    assert result.react_prompt_tokens == 0


def test_tool_calls_are_dispatched_and_observed_before_synthesis():
    provider = PipelineProvider(
        tool_responses=[
            (
                "",
                [ToolCallRequest("search_modules", {"query": "recode", "limit": 4})],
                (7, 3),
            ),
            (SCRIPT_2, [], (9, 5)),
        ],
    )
    pipeline = _pipeline(provider)

    result = pipeline.generate("Recode the slope raster.")

    assert result.react_turns == 2
    assert result.tool_call_count == 1
    assert result.tool_calls[0]["tool"] == "search_modules"
    assert result.tool_calls[0]["status"] == "ok"
    assert result.react_prompt_tokens == 7
    assert result.prompt_tokens == 9
    assert result.react_trace["tool_calls"][0]["observation"].find("r.recode") >= 0
    tool_message = provider.messages[1][-1]
    assert tool_message["role"] == "tool"
    assert "r.recode" in tool_message["content"]


def test_tool_ceiling_forces_one_final_synthesis_turn():
    provider = PipelineProvider(
        tool_responses=[
            ("", [ToolCallRequest("search_modules", {"query": "recode"})], (4, 2)),
            ("", [ToolCallRequest("search_modules", {"query": "slope"})], (4, 2)),
        ],
        synthesis_responses=[(SCRIPT, (8, 3))],
    )
    result = _pipeline(provider, max_tool_calls=1).generate("Recode.")

    assert result.tool_call_count == 1
    assert result.react_turns == 2
    assert result.autonomous_fallback is False
    assert result.prompt_tokens == 8
    assert "grass.tools" in result.code


def test_two_consecutive_duplicates_are_rejected_and_force_synthesis():
    duplicate_call = ToolCallRequest("search_modules", {"query": "recode"})
    provider = PipelineProvider(
        tool_responses=[
            ("", [duplicate_call], (2, 1)),
            ("", [duplicate_call], (2, 1)),
            ("", [duplicate_call], (2, 1)),
        ],
        synthesis_responses=[(SCRIPT_2, (6, 2))],
    )
    result = _pipeline(provider).generate("Recode.")

    assert result.tool_call_count == 3
    assert result.duplicate_tool_calls == 2
    assert [entry["status"] for entry in result.tool_calls] == [
        "ok",
        "duplicate",
        "duplicate",
    ]
    assert result.autonomous_fallback is False


def test_no_progress_stall_falls_back_cleanly_to_manual_kb():
    provider = PipelineProvider(
        tool_responses=[
            ("", [], (3, 0)),
            ("", [], (3, 0)),
        ],
        synthesis_responses=[(SCRIPT_2, (11, 4))],
    )
    pipeline = _pipeline(provider)

    result = pipeline.generate("Recode the slope raster.")

    assert result.autonomous_fallback is True
    assert result.fallback_reason == "no_progress_stall"
    assert result.tool_call_count == 0
    assert result.code == SCRIPT_2.strip()
    assert result.prompt_tokens == 11
    assert result.react_prompt_tokens == 6
    assert pipeline.last_system_prompt is not None


# --------------------------------------------------------------------------
# T021 — US2 guardrails
# --------------------------------------------------------------------------


def test_multi_call_responses_are_truncated_to_the_remaining_ceiling():
    requested = [
        ToolCallRequest("search_modules", {"query": f"query-{index}"})
        for index in range(4)
    ]
    provider = PipelineProvider(
        tool_responses=[("", requested, (3, 1))],
        synthesis_responses=[(SCRIPT_2, (5, 2))],
    )

    result = _pipeline(provider, max_tool_calls=2).generate("Recode.")

    assert result.tool_call_count == 2
    assert len(result.tool_calls) == 2
    assert result.tool_call_count == len(result.tool_calls)
    assert result.autonomous_fallback is False
    assert "grass.tools" in result.code


def test_duplicates_are_counted_without_reexecuting_the_tool():
    duplicate = ToolCallRequest("search_modules", {"query": "recode"})
    provider = PipelineProvider(
        tool_responses=[
            ("", [duplicate], (2, 1)),
            ("", [duplicate], (2, 1)),
            ("", [duplicate], (2, 1)),
        ],
        synthesis_responses=[(SCRIPT_2, (6, 2))],
    )
    retriever = PipelineRetriever()

    result = _pipeline(provider, retriever=retriever).generate("Recode.")

    assert retriever.retrieve_calls == 1, "the duplicate must not re-execute"
    assert result.tool_call_count == 3
    assert result.duplicate_tool_calls == 2
    assert [entry["status"] for entry in result.tool_calls] == [
        "ok",
        "duplicate",
        "duplicate",
    ]
    duplicate_notice = result.react_trace["tool_calls"][1]["observation"]
    assert "Duplicate tool call rejected" in duplicate_notice


def test_failed_forced_synthesis_records_the_duplicate_fallback_reason():
    duplicate = ToolCallRequest("search_modules", {"query": "recode"})
    provider = PipelineProvider(
        tool_responses=[
            ("", [duplicate], (2, 1)),
            ("", [duplicate], (2, 1)),
            ("", [duplicate], (2, 1)),
        ],
        synthesis_responses=[
            ("", (2, 0)),  # forced synthesis fails
            (SCRIPT_2, (4, 2)),  # clean manual-kb fallback
        ],
    )

    result = _pipeline(provider).generate("Recode.")

    assert result.autonomous_fallback is True
    assert result.fallback_reason == "consecutive_duplicate_tool_calls"
    assert result.duplicate_tool_calls == 2
    assert result.code == SCRIPT_2.strip()


def test_react_turns_never_exceed_max_tool_calls_plus_two():
    mixed = [
        ("", [], (1, 0)),
        ("", [ToolCallRequest("search_modules", {"query": "a"})], (1, 0)),
        ("", [], (1, 0)),
        ("", [ToolCallRequest("search_modules", {"query": "b"})], (1, 0)),
        ("", [], (1, 0)),
        ("", [ToolCallRequest("search_modules", {"query": "c"})], (1, 0)),
    ]
    provider = PipelineProvider(
        tool_responses=mixed,
        synthesis_responses=[(SCRIPT_2, (4, 2))],
    )

    result = _pipeline(provider, max_tool_calls=4).generate("Recode.")

    assert result.react_turns == 6
    assert result.react_turns <= 4 + 2
    assert result.autonomous_fallback is True
    assert result.fallback_reason == "no_progress_stall"


class TimeoutProvider(PipelineProvider):
    def chat_with_tools(self, messages, tools=None, options=None):
        self.messages.append(messages)
        raise TimeoutError("provider turn timed out")


def test_provider_timeout_triggers_provider_timeout_fallback():
    provider = TimeoutProvider(synthesis_responses=[(SCRIPT, (3, 2))])

    result = _pipeline(provider).generate("Recode.")

    assert result.autonomous_fallback is True
    assert result.fallback_reason == "provider_timeout"
    assert result.react_turns == 1
    assert result.code == SCRIPT.strip()


def test_manual_card_budget_overflow_closes_tool_calling():
    provider = PipelineProvider(
        tool_responses=[
            (
                "",
                [ToolCallRequest("get_manual_card", {"module_name": "r.recode"})],
                (2, 1),
            )
        ],
        synthesis_responses=[(SCRIPT_2, (5, 2))],
    )
    config = GenerationConfig(
        pipeline="autonomous",
        num_ctx=8192,
        max_tool_calls=6,
        manual_context_tokens=1,
    )
    pipeline = AutonomousPipeline(
        provider=provider,
        retriever=PipelineRetriever(),
        config=config,
        inventory=MapInventory(rasters=("elevation",), vectors=("roads",)),
    )

    result = pipeline.generate("Recode.")

    assert result.tool_call_count == 1
    assert result.tool_calls[0]["status"] == "budget_exceeded"
    assert result.autonomous_fallback is False
    assert "grass.tools" in result.code


def test_context_guard_closes_tool_calling(monkeypatch):
    import grass_agent.autonomous as autonomous_module

    monkeypatch.setattr(autonomous_module, "estimate_tokens", lambda text: 10**9)
    provider = PipelineProvider(
        tool_responses=[
            ("", [ToolCallRequest("search_modules", {"query": "recode"})], (2, 1))
        ],
        synthesis_responses=[(SCRIPT_2, (5, 2))],
    )

    result = _pipeline(provider).generate("Recode.")

    assert result.tool_call_count == 1
    assert result.autonomous_fallback is True
    assert result.fallback_reason == "no_progress_stall"


def test_each_generate_call_starts_with_a_clean_attempt_state():
    provider = PipelineProvider(
        tool_responses=[
            (
                "",
                [ToolCallRequest("get_manual_card", {"module_name": "r.recode"})],
                (2, 1),
            ),
            (SCRIPT_2, [], (3, 2)),
            (SCRIPT, [], (3, 2)),
        ]
    )
    pipeline = _pipeline(provider)

    first = pipeline.generate("Recode.")
    second = pipeline.generate("Generate directly.")

    assert first.manual_cards
    assert first.tool_call_count == 1
    assert second.tool_calls == []
    assert second.tool_call_count == 0
    assert second.manual_cards == []
    assert second.inspected_maps == []
    assert second.react_prompt_tokens == 0


def test_unknown_tools_return_structured_diagnostics():
    provider = PipelineProvider(
        tool_responses=[
            ("", [ToolCallRequest("r.recode", {"input": "slope"})], (2, 1)),
            (SCRIPT_2, [], (3, 2)),
        ],
    )

    result = _pipeline(provider).generate("Recode.")

    assert result.tool_calls[0]["status"] == "unknown_tool"
    observation = result.react_trace["tool_calls"][0]["observation"]
    assert "Unknown tool 'r.recode'" in observation
    assert "search_modules, get_manual_card, describe_vector, describe_raster" in observation
    assert result.autonomous_fallback is False
