"""Feature 005 US2/US3 integration tests.

Covers the Attempt 2+ single-shot ``Healer`` handoff, persisted autonomous
telemetry (``case_result.json`` + ``attempt_N.trace.json``), pipeline
invariants, resume isolation, and four-mode Gate 3 reporting.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks import run_gate2
from code_generator import PipelineGenerationResult
from config import GenerationConfig
from grass_agent.classifier import FailureMode
from grass_agent.config import ExecutionConfig
from grass_agent.executor import AttemptOutcome
from grass_agent.healing import Healer, RepairAttempt, RepairContext
from grass_agent.inventory import MapInventory
from grass_agent.manual_context import ManualCard
from grass_agent.reporting import (
    aggregate,
    render_gate3_markdown,
    render_pipeline_ablation,
)
from grass_agent.results import (
    OUTCOME_EXECUTED_OK,
    Attempt,
    CaseResult,
    ResumeKey,
    ResultValidationError,
    _check_pipeline_invariants,
    check_invariants,
    load,
    save_trace_artifact,
    trace_artifact_path,
)
from rag_retriever import ToolDoc
from tests.conftest import FakeOllamaProvider, FakeRetriever, socket_guard


# --------------------------------------------------------------------------
# T022 — Healer layer_metadata handoff
# --------------------------------------------------------------------------


def _context(**overrides) -> RepairContext:
    values = dict(
        original_prompt="Recode slope",
        previous_code="print('old')",
        error_text="ERROR: boom",
        tool_documentation="docs",
    )
    values.update(overrides)
    return RepairContext(**values)


def test_layer_metadata_renders_an_authoritative_block():
    message = _context(
        layer_metadata="Raster Map: elevation@PERMANENT\nStorage Type: FCELL"
    ).to_user_message()
    assert "### Inspected Layer Metadata (authoritative)" in message
    assert "Raster Map: elevation@PERMANENT" in message
    assert "Storage Type: FCELL" in message


def test_empty_layer_metadata_keeps_the_repair_prompt_unchanged():
    baseline = _context().to_user_message()
    with_empty = _context(layer_metadata="").to_user_message()
    assert baseline == with_empty
    assert "### Inspected Layer Metadata (authoritative)" not in with_empty


def test_healer_build_context_carries_layer_metadata():
    provider = FakeOllamaProvider()
    retriever = FakeRetriever(
        [
            ToolDoc(
                name="r.recode",
                category="r",
                description="Recode",
                signature="r_recode(input, output, rules)",
                example="",
                params={
                    "input": {"required": True},
                    "output": {"required": True},
                    "rules": {"required": True},
                },
                similarity=1.0,
            )
        ]
    )
    healer = Healer(
        GenerationConfig(pipeline="autonomous"),
        provider,
        retriever,
        pipeline="autonomous",
    )
    metadata = "Raster Map: slope@PERMANENT\nStorage Type: FCELL"

    context = healer.build_context(
        original_prompt="Recode slope",
        previous_code="print('old')",
        error_text="ERROR: boom",
        failing_tool="r.recode",
        layer_metadata=metadata,
    )

    assert context.layer_metadata == metadata
    assert "### Inspected Layer Metadata (authoritative)" in context.to_user_message()

    empty = healer.build_context(
        original_prompt="Recode slope",
        previous_code="print('old')",
        error_text="ERROR: boom",
        failing_tool="r.recode",
    )
    assert "### Inspected Layer Metadata (authoritative)" not in empty.to_user_message()


# --------------------------------------------------------------------------
# T030 — serialization, trace artifact, invariants, run_case round-trip
# --------------------------------------------------------------------------


def _autonomous_key(max_tool_calls: int = 6) -> ResumeKey:
    return ResumeKey(
        model="m",
        max_retries=2,
        timeout=120,
        attempt1_source="fresh",
        max_static_retries=2,
        max_runtime_retries=2,
        harness="gate3",
        pipeline="autonomous",
        num_ctx=8192,
        manual_context_tokens=3686,
        max_tool_calls=max_tool_calls,
    )


def _attempt(**overrides) -> Attempt:
    values = dict(
        ordinal=1,
        pipeline="autonomous",
        num_ctx=8192,
        manual_context_tokens=3686,
        static_passed=True,
        outcome=OUTCOME_EXECUTED_OK,
        new_maps={"raster": ["slope"], "vector": []},
        react_turns=2,
        tool_calls=[
            {
                "turn": 1,
                "tool": "describe_raster",
                "args": {"map_name": "elevation"},
                "status": "ok",
                "tokens": 20,
            },
            {
                "turn": 1,
                "tool": "describe_raster",
                "args": {"map_name": "elevation"},
                "status": "duplicate",
                "tokens": 20,
            },
        ],
        tool_call_count=2,
        duplicate_tool_calls=1,
        inspected_maps=["elevation"],
        react_prompt_tokens=11,
        react_completion_tokens=3,
    )
    values.update(overrides)
    return Attempt(**values)


def _result(attempts=None, key=None) -> CaseResult:
    result = CaseResult(
        tc_id="tc_auto",
        status="complete",
        resume_key=key or _autonomous_key(),
        attempts=list(attempts or [_attempt()]),
        harness_version="gate3",
    )
    result.recompute_verdicts()
    return result


def test_all_historical_case_results_load_with_defaulted_feature_005_fields():
    paths = sorted(
        path
        for base in Path("benchmarks").glob("pilot_evidence*")
        for path in base.rglob("case_result.json")
    )
    assert paths, "the repository ships historical case_result.json artifacts"
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded = CaseResult.from_dict(payload)
        for attempt_payload in payload.get("attempts", []):
            attempt = next(
                item for item in loaded.attempts
                if item.ordinal == attempt_payload.get("ordinal", 1)
            )
            # Only pre-Feature-005 records must default every telemetry field.
            if "react_turns" not in attempt_payload:
                assert attempt.react_turns == 0
                assert attempt.tool_calls == []
                assert attempt.tool_call_count == 0
                assert attempt.duplicate_tool_calls == 0
                assert attempt.inspected_maps == []
                assert attempt.autonomous_fallback is False
                assert attempt.react_prompt_tokens == 0
                assert attempt.react_completion_tokens == 0
            # WIND audit is newer than every shipped artifact.
            assert attempt.wind_hash_before == ""
            assert attempt.wind_hash_after == ""
            assert attempt.wind_unchanged is True


def test_trace_artifact_is_written_atomically_with_the_full_payload(tmp_path):
    payload = {
        "pipeline": "autonomous",
        "max_tool_calls": 6,
        "react_turns": 2,
        "tool_call_count": 1,
        "duplicate_tool_calls": 0,
        "inspected_maps": ["elevation"],
        "retrieved_tools": ["r.recode"],
        "manual_tokens": 120,
        "manual_omissions": [],
        "react_prompt_tokens": 10,
        "react_completion_tokens": 2,
        "synthesis_prompt_tokens": 8,
        "synthesis_completion_tokens": 4,
        "autonomous_fallback": False,
        "fallback_reason": "",
        "tool_calls": [],
    }
    path = save_trace_artifact(tmp_path, "tc_auto", 1, payload)

    assert path == trace_artifact_path(tmp_path, "tc_auto", 1)
    assert path.name == "attempt_1.trace.json"
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert not path.with_suffix(".json.part").exists()

    save_trace_artifact(tmp_path, "tc_auto", 1, {**payload, "react_turns": 3})
    assert json.loads(path.read_text(encoding="utf-8"))["react_turns"] == 3


def test_pipeline_invariants_accept_a_valid_autonomous_record():
    _check_pipeline_invariants(_result())


@pytest.mark.parametrize(
    "attempt",
    [
        _attempt(tool_call_count=1),
        _attempt(
            tool_calls=[
                {
                    "turn": 1,
                    "tool": "describe_raster",
                    "args": {},
                    "status": "ok",
                    "tokens": 1,
                }
            ]
            * 7,
            tool_call_count=7,
            duplicate_tool_calls=0,
        ),
        _attempt(duplicate_tool_calls=0),
        _attempt(react_turns=9),
        _attempt(planned_tools=["r.recode"]),
    ],
)
def test_pipeline_invariants_reject_invalid_autonomous_bounds(attempt):
    with pytest.raises(ResultValidationError):
        _check_pipeline_invariants(_result(attempts=[attempt]))


def test_cross_mode_isolation_rejects_react_fields_outside_autonomous():
    attempt = Attempt(
        ordinal=1,
        pipeline="manual-kb",
        num_ctx=8192,
        manual_context_tokens=3686,
        static_passed=True,
        outcome=OUTCOME_EXECUTED_OK,
        new_maps={"raster": ["x"], "vector": []},
        react_turns=1,
    )
    result = CaseResult(
        tc_id="tc",
        status="complete",
        resume_key=ResumeKey(
            "m", 2, 120, "fresh", 2, 2, "gate3", "manual-kb", 8192, 3686
        ),
        attempts=[attempt],
        harness_version="gate3",
    )
    result.recompute_verdicts()
    with pytest.raises(ResultValidationError):
        _check_pipeline_invariants(result)


def test_repair_attempts_must_not_reenter_the_react_loop():
    attempt = _attempt(ordinal=2, budget_tier="runtime", react_turns=1)
    with pytest.raises(ResultValidationError):
        _check_pipeline_invariants(_result(attempts=[_attempt(), attempt]))


def test_resume_key_isolates_autonomous_mode_and_tool_ceiling():
    base = _autonomous_key(max_tool_calls=6)
    same = _autonomous_key(max_tool_calls=6)
    different = _autonomous_key(max_tool_calls=7)
    assert base.matches(same)
    assert not base.matches(different)

    legacy = ResumeKey("m", 2, 120, "fresh", 2, 2, "gate3", "legacy", 8192, 3686)
    legacy_same = ResumeKey(
        "m", 2, 120, "fresh", 2, 2, "gate3", "legacy", 8192, 3686, max_tool_calls=12
    )
    assert legacy.matches(legacy_same)


# --------------------------------------------------------------------------
# T030/T034 — populated generation result round-trips through run_case()
# --------------------------------------------------------------------------


class _StaticRetriever:
    def get_tool(self, name):
        return None


class _RecordingGenerator:
    def __init__(self, generation):
        self.config = GenerationConfig(pipeline="autonomous", num_ctx=8192)
        self.retriever = _StaticRetriever()
        self.provider = SimpleNamespace(
            last_stats={"prompt_tokens": 0, "completion_tokens": 0}
        )
        self.generation = generation
        self.calls = 0

    def generate_result(self, request, **kwargs):
        self.calls += 1
        return self.generation


class _RecordingHealer:
    def __init__(self):
        self.contexts = []

    def build_context(self, **kwargs):
        self.contexts.append(kwargs)
        return kwargs

    def repair(self, context, pivot=False):
        return RepairAttempt(
            code='from grass.tools import Tools\ntools = Tools()\n# repaired\n',
            prompt_tokens=4,
            completion_tokens=2,
            pivot_used=False,
        )


class _Execution:
    def __init__(self, outcome, new_maps=None):
        self.outcome = outcome
        self.exit_code = 0 if outcome is AttemptOutcome.EXECUTED_OK else 1
        self.signal_name = None
        self.timed_out = False
        self.failure_mode = (
            None
            if outcome is AttemptOutcome.EXECUTED_OK
            else FailureMode.GENERAL_EXCEPTION
        )
        self.failing_tool = None
        self.error_excerpt = "" if outcome is AttemptOutcome.EXECUTED_OK else "ERROR: boom"
        self.stdout = ""
        self.stderr = self.error_excerpt
        self.latency_s = 0.01
        self.new_maps = new_maps or {"raster": [], "vector": []}
        self.semantic = None

    @property
    def succeeded(self):
        return self.outcome is AttemptOutcome.EXECUTED_OK


class _Executor:
    def __init__(self):
        self.calls = 0

    def execute(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return _Execution(AttemptOutcome.RUNTIME_FAILED)
        return _Execution(
            AttemptOutcome.EXECUTED_OK, {"raster": ["slope"], "vector": []}
        )


def _populated_generation() -> PipelineGenerationResult:
    trace = {
        "pipeline": "autonomous",
        "max_tool_calls": 6,
        "react_turns": 3,
        "tool_call_count": 2,
        "duplicate_tool_calls": 1,
        "inspected_maps": ["elevation"],
        "retrieved_tools": ["r.recode"],
        "manual_tokens": 100,
        "manual_omissions": [],
        "react_prompt_tokens": 22,
        "react_completion_tokens": 4,
        "synthesis_prompt_tokens": 11,
        "synthesis_completion_tokens": 5,
        "autonomous_fallback": False,
        "fallback_reason": "",
        "tool_calls": [],
    }
    return PipelineGenerationResult(
        code="from grass.tools import Tools\ntools = Tools()\n",
        prompt_tokens=11,
        completion_tokens=5,
        manual_cards=[
            ManualCard(tool="r.recode", rendered="### r.recode\nAPI: r_recode(...)")
        ],
        manual_tokens=100,
        react_turns=3,
        tool_calls=[
            {
                "turn": 1,
                "tool": "describe_raster",
                "args": {"map_name": "elevation"},
                "status": "ok",
                "tokens": 20,
            },
            {
                "turn": 2,
                "tool": "describe_raster",
                "args": {"map_name": "elevation"},
                "status": "duplicate",
                "tokens": 20,
            },
        ],
        tool_call_count=2,
        duplicate_tool_calls=1,
        inspected_maps=["elevation"],
        layer_metadata_block=(
            "Raster Map: elevation@PERMANENT\nStorage Type: FCELL"
        ),
        autonomous_fallback=False,
        fallback_reason="",
        react_prompt_tokens=22,
        react_completion_tokens=4,
        react_trace=trace,
    )


def test_run_case_persists_feature_005_telemetry_and_healer_handoff(tmp_path):
    output = tmp_path / "out"
    config = ExecutionConfig(
        harness="gate3",
        pipeline="autonomous",
        num_ctx=8192,
        max_tool_calls=6,
        tool_timeout_s=15,
        max_static_retries=1,
        max_runtime_retries=1,
        output_dir=str(output),
        timeout_s=120,
    )
    key = _autonomous_key()
    case = {
        "id": "tc_auto",
        "tier": 1,
        "category": "single_tool",
        "prompt": "Recode slope.",
        "auxiliary_inputs": [],
    }
    generator = _RecordingGenerator(_populated_generation())
    healer = _RecordingHealer()
    executor = _Executor()

    result = run_gate2.run_case(
        case,
        config,
        generator,
        healer,
        executor,
        tmp_path,
        output,
        key,
    )

    from grass_agent.results import load as load_case

    persisted = load_case(output, "tc_auto")
    assert persisted is not None
    first = persisted.attempts[0]
    assert first.react_turns == 3
    assert first.tool_call_count == 2
    assert len(first.tool_calls) == 2
    assert first.duplicate_tool_calls == 1
    assert first.inspected_maps == ["elevation"]
    assert first.autonomous_fallback is False
    assert first.react_prompt_tokens == 22
    assert first.react_completion_tokens == 4
    assert first.prompt_tokens == 11
    assert first.completion_tokens == 5

    trace = json.loads(
        (output / "tc_auto" / "attempt_1.trace.json").read_text(encoding="utf-8")
    )
    assert trace["react_turns"] == 3
    assert trace["tool_call_count"] == 2

    second = persisted.attempts[1]
    assert second.react_turns == 0
    assert second.tool_call_count == 0
    assert second.budget_tier == "runtime"
    assert healer.contexts
    assert healer.contexts[0]["layer_metadata"].startswith(
        "Raster Map: elevation@PERMANENT"
    )
    assert "### r.recode" in healer.contexts[0]["manual_card"]

    check_invariants(
        persisted,
        2,
        root=output / "tc_auto",
        max_static_retries=1,
        max_runtime_retries=1,
    )


# --------------------------------------------------------------------------
# T031 — reporting aggregates, diagnostics, ablation, offline audit
# --------------------------------------------------------------------------


def _report_result(tc_id: str) -> CaseResult:
    attempt = _attempt()
    result = CaseResult(
        tc_id=tc_id,
        tier=1,
        category="single_tool",
        status="complete",
        resume_key=_autonomous_key(),
        attempts=[attempt],
        harness_version="gate3",
        semantic_declared=True,
        semantic_evaluated=False,
        pass_at_semantic=None,
    )
    result.recompute_verdicts()
    result.semantic_declared = True
    return result


def test_run_summary_aggregates_autonomous_telemetry():
    result = _report_result("tc_auto")
    summary = aggregate(
        [result],
        model="m",
        suites=["pilot"],
        max_retries=2,
        timeout_s=120,
        attempt1_source="fresh",
        resume_key=_autonomous_key(),
        cases_total=1,
        pipeline="autonomous",
        num_ctx=8192,
        manual_context_tokens=3686,
        max_tool_calls=6,
    )

    assert summary.max_tool_calls == 6
    assert summary.react_turns_total == 2
    assert summary.tool_calls_total == 2
    assert summary.duplicate_tool_calls == 1
    assert summary.layer_inspections == 2
    assert summary.autonomous_fallbacks == 0


def test_gate3_markdown_renders_autonomous_diagnostics_rows():
    result = _report_result("tc_auto")
    summary = aggregate(
        [result],
        model="m",
        suites=["pilot"],
        max_retries=2,
        timeout_s=120,
        attempt1_source="fresh",
        resume_key=_autonomous_key(),
        cases_total=1,
        pipeline="autonomous",
        num_ctx=8192,
        manual_context_tokens=3686,
        max_tool_calls=6,
    )
    report = render_gate3_markdown(summary, [result])
    for label in (
        "ReAct turns",
        "Tool calls",
        "Duplicate tool calls",
        "Layer inspections",
        "Autonomous fallbacks",
    ):
        assert label in report


def test_four_mode_ablation_renders_separate_denominators_and_defaults():
    rows = [
        {
            "pipeline": mode,
            "model": "m",
            "num_ctx": 8192,
            "dataset": "nc",
            "cases_completed": 10,
            "pass_at_executed": 8,
            "cases_semantic": 10,
            "pass_at_semantic": 7,
        }
        for mode in ("no-rag", "manual-kb", "planned")
    ]
    rows.append(
        {
            "pipeline": "autonomous",
            "model": "m",
            "num_ctx": 8192,
            "dataset": "nc",
            "cases_completed": 10,
            "pass_at_executed": 9,
            "cases_semantic": 10,
            "pass_at_semantic": 9,
            "tool_calls_total": 12,
            "layer_inspections": 3,
            "autonomous_fallbacks": 1,
            "tool_swaps": 2,
        }
    )

    table = render_pipeline_ablation(rows)

    assert "Tool calls" in table
    assert "Layer inspections" in table
    assert "Auto fallbacks" in table
    for mode in ("no-rag", "manual-kb", "planned", "autonomous"):
        assert f"| `{mode}`" in table
    assert "| `legacy`" not in table
    assert "12" in table and "3" in table
    assert table.count("8/10") == 3


def test_autonomous_case_is_offline_under_the_socket_guard(socket_guard):
    class OfflineProvider:
        last_stats = {"prompt_tokens": 1, "completion_tokens": 1}

        def chat_with_tools(self, messages, tools=None, options=None):
            return (
                "from grass.tools import Tools\ntools = Tools()\n",
                [],
                {"prompt_tokens": 1, "completion_tokens": 1},
            )

    class OfflineRetriever:
        def get_tool(self, name):
            return None

    from grass_agent.autonomous import AutonomousPipeline

    pipeline = AutonomousPipeline(
        provider=OfflineProvider(),
        retriever=OfflineRetriever(),
        config=GenerationConfig(pipeline="autonomous"),
        inventory=MapInventory(rasters=("elevation",), vectors=("roads",)),
    )
    result = pipeline.generate("Generate offline.")
    assert result.code.startswith("from grass.tools import Tools")
    assert socket_guard == []


def test_prompt_tokens_record_only_the_final_synthesis_turn():
    from tests.test_autonomous_react import (
        PipelineProvider,
        PipelineRetriever,
        SCRIPT_2,
        _pipeline,
    )
    from llm_provider import ToolCallRequest

    provider = PipelineProvider(
        tool_responses=[
            ("", [ToolCallRequest("search_modules", {"query": "recode"})], (50, 5)),
            (SCRIPT_2, [], (9, 3)),
        ],
    )
    result = _pipeline(provider, retriever=PipelineRetriever()).generate("Recode.")

    assert result.prompt_tokens == 9
    assert result.react_prompt_tokens == 50
    assert result.prompt_tokens <= 8192
