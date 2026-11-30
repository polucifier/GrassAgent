"""WIND SHA-256 mutation detection and Gate 3 integrity evidence."""

from __future__ import annotations

from pathlib import Path

from grass_agent.inner_wrapper import wind_sha256
from grass_agent.reporting import aggregate, render_gate3_markdown
from grass_agent.results import Attempt, CaseResult, OUTCOME_EXECUTED_OK, ResumeKey


def test_wind_sha256_detects_a_region_mutation(tmp_path):
    wind = Path(tmp_path) / "WIND"
    wind.write_text("proj: 1\nnorth: 10\n", encoding="utf-8")
    before = wind_sha256(wind)
    assert len(before) == 64

    wind.write_text("proj: 1\nnorth: 20\n", encoding="utf-8")
    after = wind_sha256(wind)
    assert before != after


def _key():
    return ResumeKey(
        model="m",
        max_retries=2,
        timeout=120,
        attempt1_source="fresh",
        max_static_retries=2,
        max_runtime_retries=2,
        harness="gate3",
        pipeline="manual-kb",
        num_ctx=8192,
        manual_context_tokens=3686,
    )


def test_aggregate_counts_wind_mutations_and_report_names_the_check():
    result = CaseResult(
        tc_id="bench_tc_01",
        status="complete",
        resume_key=_key(),
        harness_version="gate3",
        attempts=[
            Attempt(
                ordinal=1,
                outcome=OUTCOME_EXECUTED_OK,
                static_passed=True,
                new_maps={"raster": ["x"], "vector": []},
                wind_hash_before="a" * 64,
                wind_hash_after="b" * 64,
                wind_unchanged=False,
            )
        ],
    )
    result.recompute_verdicts()
    summary = aggregate(
        [result],
        model="m",
        suites=["benchmark_prompts_40.json"],
        max_retries=2,
        timeout_s=120,
        attempt1_source="fresh",
        resume_key=_key(),
        cases_total=1,
        pipeline="manual-kb",
    )
    assert summary.wind_mutations == 1
    report = render_gate3_markdown(summary, [result])
    assert "Computational region (WIND) unchanged" in report
    assert "1 mutation(s)" in report
