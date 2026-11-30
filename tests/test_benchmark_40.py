"""The cleaned 40-case semantic suite and its expectation contract."""

from __future__ import annotations

from pathlib import Path

from grass_agent.semantic import (
    build_semantic_spec,
    load_expectations,
    load_pilot_suite,
    pilot_cases,
    validate_pilot_suite,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE_PATH = REPO_ROOT / "benchmarks" / "benchmark_prompts_40.json"
EXPECTATIONS_PATH = REPO_ROOT / "benchmarks" / "benchmark_expectations_40.json"


def _suite():
    return load_pilot_suite(SUITE_PATH)


def test_40_suite_has_40_unique_output_producing_cases():
    suite = _suite()
    cases = pilot_cases(suite)
    assert len(cases) == 40
    assert len({case["id"] for case in cases}) == 40
    assert suite["case_count"] == 40
    assert suite["output_prefix"] == "bench_"
    assert all(case["outputs"] for case in cases)
    assert all(case["assertions"] for case in cases)


def test_40_suite_prompts_are_natural_and_name_every_output():
    for case in pilot_cases(_suite()):
        prompt = case["prompt"]
        assert "Do not change the computational region." not in prompt
        for output in case["outputs"]:
            assert output["name"].startswith("bench_")
            assert output["name"] in prompt


def test_40_suite_passes_expectation_validation():
    violations = validate_pilot_suite(
        _suite(),
        load_expectations(EXPECTATIONS_PATH),
        reference_dir=REPO_ROOT / "benchmarks" / "pilot_reference",
    )
    assert violations == []


def test_40_suite_road_case_accepts_either_named_road_schema():
    suite = _suite()
    case = next(
        item for item in pilot_cases(suite) if item["id"] == "bench_tc_14"
    )
    assert "roadsmajor" not in case["prompt"].lower()
    spec = build_semantic_spec(case, load_expectations(EXPECTATIONS_PATH))
    any_of = next(
        assertion for assertion in spec["assertions"] if assertion["check"] == "any_of"
    )
    schemas = [tuple(alt["columns"]) for alt in any_of["any_of"]]
    assert schemas == [("cat", "ROAD_NAME"), ("cat", "STNAME")]


def test_40_suite_keeps_structural_assertions_narrow():
    suite = _suite()
    for case in pilot_cases(suite):
        for assertion in case["assertions"]:
            if assertion["check"] == "feature_count":
                assert assertion.get("min", 1) >= 1
            if assertion["check"] == "any_of":
                assert len(assertion["any_of"]) >= 2
