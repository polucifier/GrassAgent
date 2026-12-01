"""Feature 005 extension: seeded-autonomous Step-0 cards and layer metadata."""

from __future__ import annotations

import pytest

from benchmarks import run_gate2
from config import GenerationConfig
from grass_agent.autonomous import AutonomousPipeline, ToolResult
from grass_agent.config import ExecutionConfig
from grass_agent.inventory import MapInventory
from grass_agent.reporting import render_pipeline_ablation
from grass_agent.results import Attempt, CaseResult, ResumeKey, check_invariants
from llm_provider import ToolCallRequest
from tests.test_autonomous_react import (
    SCRIPT,
    PipelineProvider,
    PipelineRetriever,
)


def _inventory() -> MapInventory:
    return MapInventory(
        rasters=("elevation", "geology"),
        vectors=("streams", "roadsmajor", "hospitals", "geology"),
    )


def _fake_raster(map_name, **kwargs):
    return ToolResult(
        status="ok",
        observation=(
            f"Raster Map: {map_name}@PERMANENT\n"
            "Storage Type: FCELL (floating-point)"
        ),
        tool="describe_raster",
        data={"map_name": map_name},
    )


def _fake_vector(map_name, **kwargs):
    return ToolResult(
        status="ok",
        observation=(
            f"Vector Map: {map_name}@PERMANENT\n"
            "Topology: primitives=12, points=0, lines=12, areas=0"
        ),
        tool="describe_vector",
        data={"map_name": map_name},
    )


def _seeded_pipeline(provider, retriever=None, **overrides):
    config = GenerationConfig(
        pipeline="seeded-autonomous",
        num_ctx=8192,
        max_tool_calls=overrides.pop("max_tool_calls", 6),
        rag_top_k=5,
    )
    return AutonomousPipeline(
        provider=provider,
        retriever=retriever or PipelineRetriever(),
        config=config,
        inventory=overrides.pop("inventory", _inventory()),
        seeded=True,
        **overrides,
    )


@pytest.fixture
def fake_layers(monkeypatch):
    import grass_agent.autonomous as autonomous

    monkeypatch.setattr(autonomous, "describe_raster", _fake_raster)
    monkeypatch.setattr(autonomous, "describe_vector", _fake_vector)


def test_seeded_mode_is_a_valid_five_mode_pipeline():
    config = ExecutionConfig(pipeline="seeded-autonomous")
    assert config.config_errors() == []
    assert config.effective_strict_options() is True
    assert _resolved().pipeline == "manual-kb"
    assert _resolved("--pipeline", "seeded-autonomous").pipeline == (
        "seeded-autonomous"
    )


def _resolved(*argv):
    return run_gate2.resolve_config(
        run_gate2.build_parser().parse_args(list(argv))
    )


def test_step0_injects_cards_and_layer_metadata(fake_layers):
    provider = PipelineProvider(tool_responses=[(SCRIPT, [], (5, 6))])
    pipeline = _seeded_pipeline(provider)

    result = pipeline.generate(
        "Buffer the stream network using elevation and inspect hospital points."
    )

    user_message = provider.messages[0][1]["content"]
    assert "### Pre-fetched Manual Cards (authoritative)" in user_message
    assert "r.recode" in user_message
    assert "### Pre-inspected Layer Metadata (authoritative)" in user_message
    assert "Raster Map: elevation@PERMANENT" in user_message
    assert "Vector Map: streams@PERMANENT" in user_message
    assert "Vector Map: hospitals@PERMANENT" in user_message
    assert "### Already Injected in Step 0" in user_message
    assert "Manual cards already provided: r.recode" in user_message
    assert "Layer metadata already provided: elevation, streams, hospitals" in user_message
    assert "Do NOT call get_manual_card" in user_message
    assert "do NOT call describe_vector or describe_raster" in user_message

    step0 = result.react_trace["step0"]
    assert "r.recode" in step0["cards"]
    assert "elevation" in step0["matched_layers"]
    assert "streams" in step0["matched_layers"]
    assert "hospitals" in step0["matched_layers"]
    assert "elevation" in step0["layers"]
    assert "streams" in step0["layers"]
    assert result.react_trace["seeded"] is True
    assert result.react_trace["pipeline"] == "seeded-autonomous"


def test_step0_prefetch_deduplicates_turn1_tool_calls(fake_layers):
    provider = PipelineProvider(
        tool_responses=[
            (
                "",
                [
                    ToolCallRequest(
                        "get_manual_card", {"module_name": "r.recode"}
                    ),
                    ToolCallRequest("describe_vector", {"map_name": "streams"}),
                ],
                (7, 3),
            ),
            (SCRIPT, [], (9, 5)),
        ]
    )
    pipeline = _seeded_pipeline(provider)

    result = pipeline.generate("Buffer the stream network.")

    assert result.tool_call_count == 2
    assert result.duplicate_tool_calls == 2
    assert [call["status"] for call in result.tool_calls] == [
        "duplicate",
        "duplicate",
    ]
    assert "pre-fetched in Step 0" in result.react_trace["tool_calls"][0][
        "observation"
    ]


def test_step0_context_survives_manual_kb_fallback(fake_layers):
    provider = PipelineProvider(
        tool_responses=[("", [], (1, 1)), ("", [], (1, 1))],
        synthesis_responses=[(SCRIPT, (4, 2))],
    )
    pipeline = _seeded_pipeline(provider)

    result = pipeline.generate("Buffer the stream network using elevation.")

    assert result.autonomous_fallback is True
    assert result.fallback_reason == "no_progress_stall"
    assert any(card.tool == "r.recode" for card in result.manual_cards)
    assert "Raster Map: elevation@PERMANENT" in result.layer_metadata_block
    assert "Vector Map: streams@PERMANENT" in result.layer_metadata_block


def test_five_mode_ablation_renders_seeded_row():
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
        for mode in (
            "no-rag",
            "manual-kb",
            "planned",
            "autonomous",
            "seeded-autonomous",
        )
    ]
    table = render_pipeline_ablation(rows)
    for mode in (
        "no-rag",
        "manual-kb",
        "planned",
        "autonomous",
        "seeded-autonomous",
    ):
        assert f"| `{mode}`" in table
    assert "| `legacy`" not in table


def test_seeded_resume_key_isolated_by_provider():
    base = dict(
        model="m",
        max_retries=2,
        timeout=120,
        attempt1_source="fresh",
        max_static_retries=2,
        max_runtime_retries=2,
        harness="gate3",
        pipeline="seeded-autonomous",
        num_ctx=8192,
        manual_context_tokens=3686,
        max_tool_calls=6,
    )
    local = ResumeKey(**base, provider="ollama", base_url="")
    remote = ResumeKey(
        **base,
        provider="openai-compat",
        base_url="https://opencode.ai/zen/go/v1/",
    )
    remote_same = ResumeKey(
        **base,
        provider="openai-compat",
        base_url="https://opencode.ai/zen/go/v1",
    )
    assert not local.matches(remote)
    assert remote.matches(remote_same)
    assert not remote.matches(
        ResumeKey(
            **base,
            provider="openai-compat",
            base_url="https://example.test/v1",
        )
    )


def test_seeded_resume_key_isolated_by_doc_sections():
    base = dict(
        model="m",
        max_retries=2,
        timeout=180,
        attempt1_source="fresh",
        max_static_retries=2,
        max_runtime_retries=2,
        harness="gate3",
        pipeline="seeded-autonomous",
        num_ctx=16384,
        manual_context_tokens=7372,
        max_tool_calls=6,
    )
    all_sections = ResumeKey(**base, doc_sections="all")
    notes_only = ResumeKey(
        **base, doc_sections="schema,description,notes"
    )
    schema_only = ResumeKey(**base, doc_sections="schema")

    assert all_sections.doc_sections == "schema,description,notes,examples"
    assert notes_only.doc_sections == "schema,description,notes"
    assert schema_only.doc_sections == "schema"
    assert not all_sections.matches(notes_only)
    assert not notes_only.matches(schema_only)

    # Older artifacts do not carry the field; they default to the full set.
    legacy = ResumeKey(**base)
    assert legacy.doc_sections == "schema,description,notes,examples"
    assert legacy.matches(all_sections)


def test_seeded_attempt_passes_autonomous_invariants():
    attempt = Attempt(
        ordinal=1,
        stage="runtime",
        outcome="executed_ok",
        static_passed=True,
        pipeline="seeded-autonomous",
        num_ctx=8192,
        manual_context_tokens=3686,
        react_turns=2,
        tool_call_count=1,
        duplicate_tool_calls=0,
        tool_calls=[{"turn": 2, "tool": "search_modules", "status": "ok"}],
        new_maps={"raster": ["x"], "vector": []},
    )
    result = CaseResult(
        tc_id="tc_seeded",
        tier=1,
        category="single_tool",
        status="complete",
        resume_key=ResumeKey(
            model="m",
            max_retries=2,
            timeout=120,
            attempt1_source="fresh",
            max_static_retries=2,
            max_runtime_retries=2,
            harness="gate3",
            pipeline="seeded-autonomous",
            num_ctx=8192,
            manual_context_tokens=3686,
            max_tool_calls=6,
        ),
        attempts=[attempt],
    )
    result.recompute_verdicts()
    check_invariants(result, 2)
