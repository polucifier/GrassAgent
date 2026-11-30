"""Feature 005 read-only tool contracts (T009, T010).

The four tools are deterministic and offline. Knowledge-base queries delegate
to the existing retriever/renderer stack, and layer inspections are gated by
``MapInventory`` before any GRASS subprocess is considered.
"""

from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from grass_agent.autonomous import (
    describe_raster,
    describe_vector,
    get_manual_card,
    search_modules,
)
from grass_agent.inventory import MapInventory
from rag_retriever import ClosedEnumOption, ModuleFlag, ToolDoc


class RecordingProvider:
    def __init__(self, embedding=None):
        self.embedding = list(embedding or [0.1, 0.2])
        self.embedding_calls: list[str] = []

    def generate_embeddings(self, text):
        self.embedding_calls.append(text)
        return list(self.embedding)


class FakeRetriever:
    def __init__(self, docs=(), closest=()):
        self.docs = {doc.name: doc for doc in docs}
        self.closest = list(closest)
        self.retrieve_calls: list[tuple[str, int]] = []

    def get_tool(self, name):
        return self.docs.get(name)

    def get_manual(self, name):
        return self.docs.get(name)

    def retrieve(self, query, query_embedding, k=5):
        self.retrieve_calls.append((query, k))
        if self.closest:
            return self.closest[:k]
        return list(self.docs.values())[:k]


def _recode() -> ToolDoc:
    return ToolDoc(
        name="r.recode",
        category="r",
        description="Recodes categorical raster maps.",
        signature="grass.tools.Tools.r_recode(input, output, rules)",
        example='tools.r_recode(input="slope", output="classes", rules="rules.txt")',
        params={
            "input": {"type": "str", "required": True},
            "output": {"type": "str", "required": True},
            "rules": {"type": "str", "required": True},
            "title": {"type": "str", "required": False},
        },
        similarity=1.0,
        flags=[ModuleFlag("a", "do not align region")],
        options={},
    )


def _clean() -> ToolDoc:
    return ToolDoc(
        name="v.clean",
        category="v",
        description="Cleans vector topology.",
        signature="grass.tools.Tools.v_clean(input, output, tool)",
        example="",
        params={
            "input": {"type": "str", "required": True},
            "output": {"type": "str", "required": True},
            "tool": {"type": "str", "required": True},
        },
        similarity=1.0,
        flags=[ModuleFlag("b", "no topology")],
        options={
            "tool": [
                ClosedEnumOption("tool", "break"),
                ClosedEnumOption("tool", "snap"),
                ClosedEnumOption("tool", "rmdupl"),
            ]
        },
    )


# --------------------------------------------------------------------------
# T009 — search_modules / get_manual_card
# --------------------------------------------------------------------------


def test_search_modules_rejects_an_empty_query_without_embedding():
    provider = RecordingProvider()
    retriever = FakeRetriever([_recode()])

    result = search_modules("   ", provider=provider, retriever=retriever)

    assert result.status == "invalid_args"
    assert "non-empty 'query'" in result.observation
    assert provider.embedding_calls == []
    assert retriever.retrieve_calls == []


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(0, 1), (-4, 1), (99, 12), ("12", 12), ("6", 6)],
)
def test_search_modules_clamps_limit_and_delegates(requested, expected):
    provider = RecordingProvider()
    retriever = FakeRetriever([_recode()])

    result = search_modules(
        "recode a raster", limit=requested, provider=provider, retriever=retriever
    )

    assert result.status == "ok"
    assert retriever.retrieve_calls == [("recode a raster", expected)]
    assert provider.embedding_calls == ["recode a raster"]


def test_search_modules_defaults_limit_and_renders_a_compact_summary():
    provider = RecordingProvider()
    retriever = FakeRetriever([_recode()])

    result = search_modules("recode a raster", provider=provider, retriever=retriever)

    assert retriever.retrieve_calls == [("recode a raster", 8)]
    assert "r.recode" in result.observation
    assert "tools.r_recode" in result.observation
    assert "get_manual_card" in result.observation


def test_get_manual_card_normalizes_tools_prefix_and_underscore_forms():
    retriever = FakeRetriever([_recode(), _clean()])

    prefixed = get_manual_card("tools.r.recode", retriever=retriever)
    underscored = get_manual_card("r_recode", retriever=retriever)
    clean = get_manual_card("v_clean", retriever=retriever)

    assert prefixed.status == "ok"
    assert underscored.status == "ok"
    assert clean.status == "ok"
    assert "r.recode" in underscored.observation
    assert "Literal" in clean.observation


def test_get_manual_card_unknown_module_lists_at_most_five_candidates():
    closest = [
        _recode(),
        _clean(),
        ToolDoc("r.reclass", "r", "", "", "", {}, 0.5),
        ToolDoc("r.mapcalc", "r", "", "", "", {}, 0.5),
        ToolDoc("r.rescale", "r", "", "", "", {}, 0.5),
        ToolDoc("r.slope.aspect", "r", "", "", "", {}, 0.5),
    ]
    provider = RecordingProvider()
    retriever = FakeRetriever([], closest=closest)

    result = get_manual_card(
        "r.reclassify", retriever=retriever, provider=provider
    )

    assert result.status == "not_found"
    assert "not found" in result.observation
    assert "r.reclass" in result.observation
    assert len(result.observation.split("Closest real modules:")[1].split(",")) <= 5


def test_get_manual_card_fails_closed_when_mandatory_sections_exceed_budget():
    retriever = FakeRetriever([_recode()])

    result = get_manual_card("r.recode", retriever=retriever, budget=1, num_ctx=8192)

    assert result.status == "budget_exceeded"
    assert "budget" in result.observation.lower()


# --------------------------------------------------------------------------
# T010 — describe_vector / describe_raster
# --------------------------------------------------------------------------

VECTOR_INFO_T = "nodes=0\npoints=0\nlines=825\nboundaries=0\ncentroids=0\nareas=0\nislands=0\nprimitives=825\nmap3d=0\n"
VECTOR_INFO_C = "INTEGER|cat\nCHARACTER|ROAD_NAME\nINTEGER|MULTILANE\n"
RASTER_INFO = (
    "datatype=FCELL\n"
    "north=228500\nsouth=215000\neast=645000\nwest=630000\n"
    "nsres=10\newres=10\nrows=1350\ncols=1500\nmin=55.57879\nmax=156.3299\n"
)


def _completed(cmd, stdout="", returncode=0, stderr=""):
    return SimpleNamespace(
        args=cmd, returncode=returncode, stdout=stdout, stderr=stderr
    )


def _vector_run(cmd, **kwargs):
    if "-t" in cmd:
        return _completed(cmd, VECTOR_INFO_T)
    if "-c" in cmd:
        return _completed(cmd, VECTOR_INFO_C)
    return _completed(cmd, "", returncode=1, stderr="unexpected")


def _raster_run(cmd, **kwargs):
    return _completed(cmd, RASTER_INFO)


def test_describe_vector_rejects_unknown_maps_without_launching_grass(
    monkeypatch, tmp_path
):
    def boom(*args, **kwargs):
        raise AssertionError("GRASS must not launch for an unknown map")

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", boom)
    inventory = MapInventory(vectors=("roads", "streams"), rasters=("elevation",))

    result = describe_vector(
        "bathymetry", inventory=inventory, dataset_project=tmp_path
    )

    assert result.status == "not_found"
    assert "Available vector maps" in result.observation
    assert "roads" in result.observation


@pytest.mark.parametrize("name", ["roads@OTHER", "roads/../../etc/passwd", "..", "  "])
def test_describe_vector_rejects_unsafe_or_foreign_names(name, monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise AssertionError("GRASS must not launch for a rejected name")

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", boom)
    inventory = MapInventory(vectors=("roads",), rasters=("elevation",))

    result = describe_vector(name, inventory=inventory, dataset_project=tmp_path)

    assert result.status == "not_found"


def test_describe_vector_notes_cross_type_matches(monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise AssertionError("GRASS must not launch for an unknown vector")

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", boom)
    inventory = MapInventory(vectors=("roads",), rasters=("elevation",))

    result = describe_vector("elevation", inventory=inventory, dataset_project=tmp_path)

    assert result.status == "not_found"
    assert "RASTER" in result.observation
    assert "describe_raster" in result.observation


def test_describe_vector_returns_topology_and_ordered_columns(monkeypatch, tmp_path):
    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", _vector_run)
    inventory = MapInventory(vectors=("roads",), rasters=())
    cache = {}

    result = describe_vector(
        "roads@PERMANENT",
        inventory=inventory,
        dataset_project=tmp_path,
        cache=cache,
    )

    assert result.status == "ok"
    assert "roads@PERMANENT" in result.observation
    assert "lines=825" in result.observation
    assert "primitives=825" in result.observation
    assert "ROAD_NAME" in result.observation
    assert result.observation.index("cat") < result.observation.index("ROAD_NAME")
    assert cache


def test_describe_vector_geometry_only_returns_empty_columns(monkeypatch, tmp_path):
    def run(cmd, **kwargs):
        if "-t" in cmd:
            return _completed(cmd, VECTOR_INFO_T)
        return _completed(
            cmd,
            "",
            returncode=1,
            stderr="Database connection for map <roads> is not defined",
        )

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", run)
    inventory = MapInventory(vectors=("roads",), rasters=())

    result = describe_vector(
        "roads", inventory=inventory, dataset_project=tmp_path, cache={}
    )

    assert result.status == "ok"
    assert "columns" not in result.observation.lower() or "Attribute Columns (0)" in result.observation
    assert "is_3d=False" in result.observation


def test_describe_vector_timeout_is_reported(monkeypatch, tmp_path):
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 15))

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", timeout)
    inventory = MapInventory(vectors=("roads",), rasters=())

    result = describe_vector("roads", inventory=inventory, dataset_project=tmp_path)

    assert result.status == "timeout"
    assert "timed out" in result.observation


def test_describe_vector_caches_per_dataset_type_and_name(monkeypatch, tmp_path):
    calls: list[list[str]] = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        return _vector_run(cmd, **kwargs)

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", run)
    inventory = MapInventory(vectors=("roads",), rasters=())
    cache = {}

    first = describe_vector(
        "roads", inventory=inventory, dataset_project=tmp_path, cache=cache
    )
    second = describe_vector(
        "roads", inventory=inventory, dataset_project=tmp_path, cache=cache
    )

    assert first.cached is False
    assert second.cached is True
    assert len(calls) == 2  # one v.info -t and one v.info -c for the first call


def test_describe_raster_reports_storage_type_region_and_range(monkeypatch, tmp_path):
    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", _raster_run)
    inventory = MapInventory(vectors=(), rasters=("elevation",))
    cache = {}

    result = describe_raster(
        "elevation@PERMANENT",
        inventory=inventory,
        dataset_project=tmp_path,
        cache=cache,
    )

    assert result.status == "ok"
    assert "elevation@PERMANENT" in result.observation
    assert "FCELL" in result.observation
    assert "r.recode" in result.observation
    assert "rows=1350" in result.observation
    assert "min=55.57879" in result.observation
    assert cache


def test_describe_raster_rejects_unknown_and_cross_type_maps(monkeypatch, tmp_path):
    def boom(*args, **kwargs):
        raise AssertionError("GRASS must not launch for an unknown raster")

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", boom)
    inventory = MapInventory(vectors=("roads",), rasters=("elevation",))

    result = describe_raster("roads", inventory=inventory, dataset_project=tmp_path)

    assert result.status == "not_found"
    assert "Available raster maps" in result.observation
    assert "VECTOR" in result.observation
    assert "describe_vector" in result.observation


def test_describe_raster_timeout_is_reported(monkeypatch, tmp_path):
    def timeout(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout", 15))

    monkeypatch.setattr("grass_agent.autonomous.subprocess.run", timeout)
    inventory = MapInventory(vectors=(), rasters=("elevation",))

    result = describe_raster("elevation", inventory=inventory, dataset_project=tmp_path)

    assert result.status == "timeout"
    assert "timed out" in result.observation
