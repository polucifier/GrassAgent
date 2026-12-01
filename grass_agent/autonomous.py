"""Feature 005: bounded autonomous ReAct tool-query pipeline.

Four deterministic, strictly read-only tools are exposed to the model during
Attempt 1 of ``--pipeline autonomous``:

* ``search_modules(query, limit=8)``
* ``get_manual_card(module_name)``
* ``describe_vector(map_name)``
* ``describe_raster(map_name)``

The first two reuse the offline schema-v2 knowledge base and the existing
budgeted ``ManualCard`` renderer. The layer inspectors are gated by the dataset
``MapInventory`` before a subprocess is considered, run only inside an ephemeral
``--tmp-mapset`` session against ``<map>@PERMANENT``, enforce a bounded timeout,
and cache per ``(dataset_path, map_type, map_name)``. Nothing here mutates the
persistent mapset.

``AutonomousPipeline`` wraps the turn loop, duplicate rejection, and clean
``manual-kb`` fallback. It is deliberately independent of the planner used by
Feature 004's ``planned`` mode.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from code_generator import (
    AUTONOMOUS_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    extract_python_code,
    normalize_dotted_calls,
)
from grass_agent.inventory import MapInventory
from grass_agent.manual_context import (
    ManualBudgetExceeded,
    estimate_tokens,
    render_manual_cards,
)
from llm_provider import ToolCallRequest, parse_text_tool_calls
from rag_retriever import family_alternatives, family_note

TOOL_ALLOWLIST = (
    "search_modules",
    "get_manual_card",
    "describe_vector",
    "describe_raster",
)

UNKNOWN_TOOL_MESSAGE = (
    "Error: Unknown tool '{name}'. Allowed read-only tools are: "
    "search_modules, get_manual_card, describe_vector, describe_raster."
)

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search_modules",
            "description": (
                "Hybrid search over the local offline GRASS 8.5 knowledge base "
                "to discover candidate GRASS modules for a geospatial operation."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "Keywords or natural-language description of the "
                            "geospatial operation (e.g., 'reclassify floating "
                            "point raster', 'snap clean vector duplicates')."
                        ),
                    },
                    "limit": {
                        "type": "integer",
                        "description": (
                            "Maximum number of candidate modules to return "
                            "(1-12, default 8)."
                        ),
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_manual_card",
            "description": (
                "Retrieve the authoritative, budgeted GRASS 8.5 ManualCard "
                "(grass.tools signature, flags, closed Literal[...] enums, NOTES "
                "constraints, examples, and alternatives) for a single module."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "module_name": {
                        "type": "string",
                        "description": (
                            "GRASS module name in dotted or underscore form "
                            "(e.g., 'r.recode', 'v.clean', 'r.viewshed', or "
                            "'r_recode')."
                        ),
                    }
                },
                "required": ["module_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_vector",
            "description": (
                "Read-only inspection of a vector map in the active dataset: "
                "returns geometry topology counts (v.info -t) and attribute table "
                "column names and SQL types (v.info -c)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "map_name": {
                        "type": "string",
                        "description": (
                            "Name of the vector map in the active dataset "
                            "(e.g., 'roads', 'streams', 'firestations')."
                        ),
                    }
                },
                "required": ["map_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_raster",
            "description": (
                "Read-only inspection of a raster map in the active dataset: "
                "returns storage data type (CELL integer vs FCELL/DCELL "
                "floating-point), spatial resolution/extent (r.info -g), and "
                "min/max value range (r.info -r)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "map_name": {
                        "type": "string",
                        "description": (
                            "Name of the raster map in the active dataset "
                            "(e.g., 'elevation', 'landuse', 'slope')."
                        ),
                    }
                },
                "required": ["map_name"],
            },
        },
    },
]


@dataclass
class ToolResult:
    """Structured outcome of one read-only tool invocation."""

    status: str
    observation: str
    tokens: int = 0
    cached: bool = False
    tool: str = ""
    data: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = estimate_tokens(self.observation)

    def __str__(self) -> str:  # convenience for prompt/tests
        return self.observation

    def __contains__(self, item: str) -> bool:
        return item in self.observation


@dataclass
class ToolCallRecord:
    """One recorded tool request, including rejected duplicates."""

    turn: int
    tool: str
    args: dict
    canonical_key: str
    status: str
    observation: str
    tokens: int
    cached: bool | None = None

    def summary(self) -> dict:
        """Compact projection persisted in ``Attempt.tool_calls``."""
        return {
            "turn": self.turn,
            "tool": self.tool,
            "args": dict(self.args),
            "status": self.status,
            "tokens": int(self.tokens),
        }

    def to_dict(self) -> dict:
        payload = asdict(self)
        return payload


# --------------------------------------------------------------------------
# Shared helpers
# --------------------------------------------------------------------------


def _clamp_limit(limit) -> int:
    try:
        value = int(limit)
    except (TypeError, ValueError):
        value = 8
    return min(12, max(1, value))


def _canonical_key(tool: str, arguments: dict) -> str:
    return f"{tool}:{json.dumps(arguments, sort_keys=True, default=str)}"


def _tool_doc_name(doc) -> str:
    return str(getattr(doc, "name", "") or "")


def _closest_modules(retriever, provider, query: str, limit: int = 5):
    docs = []
    embedding = None
    if provider is not None and hasattr(provider, "generate_embeddings"):
        try:
            embedding = provider.generate_embeddings(query)
        except Exception:  # noqa: BLE001 - suggestions are best effort
            embedding = None
    if retriever is not None and hasattr(retriever, "retrieve"):
        try:
            docs = list(
                retriever.retrieve(
                    query,
                    embedding if embedding is not None else [],
                    k=limit,
                )
            )
        except Exception:  # noqa: BLE001 - suggestions are best effort
            docs = []
    names = []
    for doc in docs:
        name = _tool_doc_name(doc)
        if name and name != query and name not in names:
            names.append(name)
    return names[:limit]


def _alternatives_note(doc, retriever) -> str:
    try:
        alternatives = family_alternatives(doc.name, retriever, limit=2)
    except Exception:  # noqa: BLE001 - alternatives are optional prose
        alternatives = []
    notes: list[str] = []
    primary_note = family_note(doc.name)
    if primary_note:
        notes.append(primary_note)
    if alternatives:
        names = [alternative.name for alternative in alternatives]
        alt_notes = [family_note(name) for name in names]
        detail = ", ".join(
            f"{name} ({note})" if note else name
            for name, note in zip(names, alt_notes)
        )
        notes.append(f"alternatives: {detail}")
    return f" [Note: {'; '.join(notes)}]" if notes else ""


def _render_vector_observation(map_name: str, topology: dict, columns: list[dict]) -> str:
    def _int(key: str) -> int:
        try:
            return int(str(topology.get(key, 0)).strip() or 0)
        except (TypeError, ValueError):
            return 0

    map3d = str(topology.get("map3d", "0")).strip().lower()
    is_3d = map3d in {"1", "true", "yes"}
    lines = [
        f"Vector Map: {map_name}@PERMANENT",
        (
            "Topology: "
            f"primitives={_int('primitives')}, points={_int('points')}, "
            f"lines={_int('lines')}, boundaries={_int('boundaries')}, "
            f"centroids={_int('centroids')}, areas={_int('areas')}, "
            f"islands={_int('islands')}, is_3d={is_3d}"
        ),
    ]
    if columns:
        rendered = ", ".join(
            f"{column['name']} ({column['sql_type']})" for column in columns
        )
        lines.append(f"Attribute Columns ({len(columns)}): {rendered}")
    else:
        lines.append("Attribute Columns (0): no attribute table connected")
    return "\n".join(lines)


def _render_raster_observation(map_name: str, info: dict) -> str:
    datatype = str(info.get("datatype", "unknown")).strip() or "unknown"
    hint = ""
    if datatype.upper() in {"FCELL", "DCELL"}:
        hint = (
            " (floating-point; note: integer-only tools like r.reclass require "
            "CELL input—use r.recode or r.mapcalc for floating-point rasters)"
        )
    region = (
        "Region & Resolution: "
        f"rows={info.get('rows', 'unknown')}, cols={info.get('cols', 'unknown')}, "
        f"nsres={info.get('nsres', 'unknown')}, ewres={info.get('ewres', 'unknown')} "
        f"(north={info.get('north', 'unknown')}, south={info.get('south', 'unknown')}, "
        f"east={info.get('east', 'unknown')}, west={info.get('west', 'unknown')})"
    )
    value_range = (
        f"Value Range: min={info.get('min', 'unknown')}, "
        f"max={info.get('max', 'unknown')}"
    )
    return "\n".join(
        [
            f"Raster Map: {map_name}@PERMANENT",
            f"Storage Type: {datatype}{hint}",
            region,
            value_range,
        ]
    )


def _parse_key_values(text: str) -> dict:
    parsed: dict[str, str] = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key:
            parsed[key] = value.strip()
    return parsed


def _run_grass(
    grass_bin: str,
    dataset_project,
    module: str,
    flags: list[str],
    map_name: str,
    timeout_s: float,
):
    command = [
        str(grass_bin),
        "--tmp-mapset",
        str(dataset_project),
        "--exec",
        module,
        *flags,
        f"map={map_name}@PERMANENT",
    ]
    return subprocess.run(
        command,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout_s,
    )


def _available(inventory, attribute: str) -> tuple[str, ...]:
    values = getattr(inventory, attribute, ()) if inventory is not None else ()
    return tuple(str(value) for value in (values or ()))


# Conservative prompt-to-inventory aliases for Step 0. The prompts describe
# layers functionally ("stream network", "road network") while the NC dataset
# stores them under different names; exact/plural matches still run first.
_LAYER_ALIASES = {
    "stream network": ("streams",),
    "streams network": ("streams",),
    "stream": ("streams",),
    "road network": ("roads", "roadsmajor", "streets"),
    "roads network": ("roads", "roadsmajor", "streets"),
    "road": ("roads", "roadsmajor"),
    "hospital point": ("hospitals",),
    "hospital points": ("hospitals",),
    "hospitals point": ("hospitals",),
    "school point": ("schools",),
    "school points": ("schools",),
    "elevation point": ("elev_points",),
    "elevation points": ("elev_points",),
    "elev points": ("elev_points",),
    "boundary region": ("boundary_region",),
    "land use": ("landuse",),
    "lake cells": ("lakes",),
    "lake polygons": ("lakes",),
    "geology polygons": ("geology",),
    "geology vector": ("geology",),
}


# --------------------------------------------------------------------------
# Tool 1: search_modules
# --------------------------------------------------------------------------


def search_modules(query, limit=8, provider=None, retriever=None) -> ToolResult:
    """Hybrid knowledge-base search backed by the existing retriever stack."""
    if provider is None or retriever is None:
        raise TypeError("search_modules requires provider and retriever")
    text = str(query or "").strip()
    if not text:
        return ToolResult(
            status="invalid_args",
            observation="Error: search_modules requires a non-empty 'query' string.",
            tool="search_modules",
        )
    clamped = _clamp_limit(limit)
    embedding = provider.generate_embeddings(text)
    docs = list(retriever.retrieve(text, embedding, k=clamped))

    if not docs:
        return ToolResult(
            status="ok",
            observation=(
                f'No matching GRASS modules found for query "{text}". '
                "Use broader keywords or get_manual_card for a known module."
            ),
            tool="search_modules",
        )

    lines = [f'Found {len(docs)} matching GRASS modules for query "{text}":']
    for index, doc in enumerate(docs, start=1):
        method = str(doc.name).replace(".", "_")
        description = str(getattr(doc, "description", "") or "").strip()
        line = f"{index}. {doc.name} (tools.{method})"
        if description:
            line += f" — {description}"
        line += _alternatives_note(doc, retriever)
        lines.append(line)
    lines.append(
        'Use get_manual_card(module_name="...") to inspect full parameters, '
        "flags, closed enums, and NOTES constraints before calling a tool."
    )
    return ToolResult(
        status="ok",
        observation="\n".join(lines),
        tool="search_modules",
        data={"modules": [doc.name for doc in docs]},
    )


# --------------------------------------------------------------------------
# Tool 2: get_manual_card
# --------------------------------------------------------------------------


def _normalise_module_candidates(module_name: str) -> list[str]:
    raw = str(module_name or "").strip()
    if raw.startswith("tools."):
        raw = raw[len("tools.") :]
    raw = raw.strip()
    candidates = [raw] if raw else []
    if raw and "_" in raw:
        dotted = raw.replace("_", ".")
        if dotted not in candidates:
            candidates.append(dotted)
    return candidates


def _lookup_manual(retriever, module_name: str):
    for candidate in _normalise_module_candidates(module_name):
        if not candidate:
            continue
        doc = None
        if hasattr(retriever, "get_manual"):
            doc = retriever.get_manual(candidate)
        if doc is None and hasattr(retriever, "get_tool"):
            doc = retriever.get_tool(candidate)
        if doc is not None:
            return doc
    return None


def get_manual_card(
    module_name,
    retriever=None,
    provider=None,
    budget=None,
    num_ctx: int = 16384,
    collected_records=None,
    collected_alternatives=None,
    doc_sections=None,
) -> ToolResult:
    """Budgeted manual card lookup with deterministic not-found suggestions."""
    if retriever is None:
        raise TypeError("get_manual_card requires a retriever")
    raw = str(module_name or "").strip()
    if not raw:
        return ToolResult(
            status="invalid_args",
            observation="Error: get_manual_card requires a non-empty 'module_name' string.",
            tool="get_manual_card",
        )

    record = _lookup_manual(retriever, raw)
    if record is None:
        requested = _normalise_module_candidates(raw)[0] if _normalise_module_candidates(raw) else raw
        closest = _closest_modules(retriever, provider, requested, limit=5)
        suffix = (
            " Closest real modules: " + ", ".join(closest) + "."
            if closest
            else ""
        )
        return ToolResult(
            status="not_found",
            observation=(
                f"Error: Module '{requested}' not found in the local GRASS 8.5 "
                f"knowledge base.{suffix}"
            ),
            tool="get_manual_card",
        )

    effective_budget = int(0.45 * num_ctx) if budget is None else int(budget)
    records = list(collected_records or [])
    if not any(_tool_doc_name(existing) == record.name for existing in records):
        records.append(record)
    alternatives_map = dict(collected_alternatives or {})
    if record.name not in alternatives_map:
        try:
            alternatives_map[record.name] = family_alternatives(
                record.name, retriever, limit=2
            )
        except Exception:  # noqa: BLE001 - alternatives are optional prose
            alternatives_map[record.name] = []

    try:
        rendered = render_manual_cards(
            records,
            budget=effective_budget,
            num_ctx=num_ctx,
            alternatives=alternatives_map,
            doc_sections=doc_sections,
        )
    except ManualBudgetExceeded:
        return ToolResult(
            status="budget_exceeded",
            observation=(
                "Documentation budget reached; adding this manual card would "
                "overflow the mandatory sections. Use the manual cards already "
                "retrieved and emit the final executable Python script now."
            ),
            tool="get_manual_card",
        )

    card = next(
        (candidate for candidate in rendered.cards if candidate.tool == record.name),
        None,
    )
    observation = card.rendered if card is not None else rendered.text
    return ToolResult(
        status="ok",
        observation=observation,
        tool="get_manual_card",
        data={
            "record": record,
            "card": card,
            "alternatives": alternatives_map,
            "manual_tokens": rendered.tokens,
            "manual_omissions": rendered.omissions,
            "cards": rendered.cards,
        },
    )


# --------------------------------------------------------------------------
# Tools 3 & 4: read-only layer inspection
# --------------------------------------------------------------------------


def _canonical_map_name(map_name) -> tuple[str, str]:
    """Return (canonical_name, error_observation)."""
    raw = str(map_name or "").strip()
    canonical = raw
    if canonical.lower().endswith("@permanent"):
        canonical = canonical[: -len("@PERMANENT")].strip()
    if not canonical:
        return canonical, "Error: map_name must be a non-empty string."
    if "@" in canonical or "/" in canonical or ".." in canonical:
        return canonical, f"Error: invalid map name '{raw}'."
    return canonical, ""


def _not_found_observation(
    kind: str,
    raw_name: str,
    canonical: str,
    inventory,
    other_kind: str,
    other_attribute: str,
) -> str:
    available = _available(inventory, f"{kind}s")
    listing = ", ".join(available) if available else "none"
    message = (
        f"Error: {kind.capitalize()} map '{raw_name}' not found in dataset "
        f"inventory. Available {kind} maps: [{listing}]."
    )
    other = _available(inventory, other_attribute)
    if canonical and canonical in other:
        message += (
            f" Note: '{canonical}' is a {other_kind.upper()} map, not a "
            f"{kind} map; use describe_{other_kind}(map_name='{canonical}')."
        )
    return message


def describe_vector(
    map_name,
    inventory=None,
    dataset_project=None,
    grass_bin: str = "grass",
    tool_timeout_s: float = 15,
    cache=None,
) -> ToolResult:
    """Read-only ``v.info -t`` / ``v.info -c`` inspection."""
    raw = str(map_name or "").strip()
    canonical, problem = _canonical_map_name(raw)
    if problem:
        return ToolResult(
            status="not_found",
            observation=_not_found_observation(
                "vector", raw, canonical, inventory, "raster", "rasters"
            ),
            tool="describe_vector",
        )

    if inventory is not None and not inventory.is_empty():
        if canonical not in inventory.vectors:
            return ToolResult(
                status="not_found",
                observation=_not_found_observation(
                    "vector", raw, canonical, inventory, "raster", "rasters"
                ),
                tool="describe_vector",
            )

    cache = cache if cache is not None else {}
    cache_key = (str(dataset_project), "vector", canonical)
    if cache_key in cache:
        cached = cache[cache_key]
        return ToolResult(
            status=cached.status,
            observation=cached.observation,
            tokens=cached.tokens,
            cached=True,
            tool="describe_vector",
        )

    if dataset_project is None:
        return ToolResult(
            status="error",
            observation=(
                "Error: describe_vector requires an active dataset project."
            ),
            tool="describe_vector",
        )

    try:
        topology_result = _run_grass(
            grass_bin,
            dataset_project,
            "v.info",
            ["-t"],
            canonical,
            tool_timeout_s,
        )
        columns_result = _run_grass(
            grass_bin,
            dataset_project,
            "v.info",
            ["-c"],
            canonical,
            tool_timeout_s,
        )
    except subprocess.TimeoutExpired:
        return ToolResult(
            status="timeout",
            observation=(
                f"Error: describe_vector('{canonical}') timed out after "
                f"{tool_timeout_s}s."
            ),
            tool="describe_vector",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ToolResult(
            status="error",
            observation=f"Error: describe_vector('{canonical}') failed: {exc}",
            tool="describe_vector",
        )

    if topology_result.returncode != 0:
        diagnostic = (topology_result.stderr or topology_result.stdout or "").strip()
        result = ToolResult(
            status="error",
            observation=(
                f"Error: v.info -t failed for vector map '{canonical}'. "
                f"{diagnostic}".strip()
            ),
            tool="describe_vector",
        )
        cache[cache_key] = result
        return result

    topology = _parse_key_values(topology_result.stdout or "")
    columns: list[dict] = []
    stderr = columns_result.stderr or ""
    if columns_result.returncode == 0 and "Database connection" not in stderr:
        for line in (columns_result.stdout or "").splitlines():
            if "|" not in line:
                continue
            sql_type, _, name = line.partition("|")
            sql_type, name = sql_type.strip(), name.strip()
            if name:
                columns.append({"name": name, "sql_type": sql_type})
    elif "Database connection" in stderr:
        columns = []

    observation = _render_vector_observation(canonical, topology, columns)
    result = ToolResult(
        status="ok",
        observation=observation,
        tool="describe_vector",
        data={"map_name": canonical, "columns": columns, "topology": topology},
    )
    cache[cache_key] = result
    return result


def describe_raster(
    map_name,
    inventory=None,
    dataset_project=None,
    grass_bin: str = "grass",
    tool_timeout_s: float = 15,
    cache=None,
) -> ToolResult:
    """Read-only ``r.info -g`` / ``r.info -r`` inspection."""
    raw = str(map_name or "").strip()
    canonical, problem = _canonical_map_name(raw)
    if problem:
        return ToolResult(
            status="not_found",
            observation=_not_found_observation(
                "raster", raw, canonical, inventory, "vector", "vectors"
            ),
            tool="describe_raster",
        )

    if inventory is not None and not inventory.is_empty():
        if canonical not in inventory.rasters:
            return ToolResult(
                status="not_found",
                observation=_not_found_observation(
                    "raster", raw, canonical, inventory, "vector", "vectors"
                ),
                tool="describe_raster",
            )

    cache = cache if cache is not None else {}
    cache_key = (str(dataset_project), "raster", canonical)
    if cache_key in cache:
        cached = cache[cache_key]
        return ToolResult(
            status=cached.status,
            observation=cached.observation,
            tokens=cached.tokens,
            cached=True,
            tool="describe_raster",
        )

    if dataset_project is None:
        return ToolResult(
            status="error",
            observation=(
                "Error: describe_raster requires an active dataset project."
            ),
            tool="describe_raster",
        )

    try:
        info_result = _run_grass(
            grass_bin,
            dataset_project,
            "r.info",
            ["-g", "-r"],
            canonical,
            tool_timeout_s,
        )
        stdout = info_result.stdout or ""
        stderr = info_result.stderr or ""
        if info_result.returncode != 0:
            # Some builds reject the combined flags; run them sequentially.
            general = _run_grass(
                grass_bin,
                dataset_project,
                "r.info",
                ["-g"],
                canonical,
                tool_timeout_s,
            )
            ranges = _run_grass(
                grass_bin,
                dataset_project,
                "r.info",
                ["-r"],
                canonical,
                tool_timeout_s,
            )
            if general.returncode != 0:
                raise subprocess.SubprocessError(
                    (general.stderr or general.stdout or stderr or "").strip()
                )
            stdout = (general.stdout or "") + "\n" + (ranges.stdout or "")
    except subprocess.TimeoutExpired:
        return ToolResult(
            status="timeout",
            observation=(
                f"Error: describe_raster('{canonical}') timed out after "
                f"{tool_timeout_s}s."
            ),
            tool="describe_raster",
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return ToolResult(
            status="error",
            observation=f"Error: describe_raster('{canonical}') failed: {exc}",
            tool="describe_raster",
        )

    info = _parse_key_values(stdout)
    observation = _render_raster_observation(canonical, info)
    result = ToolResult(
        status="ok",
        observation=observation,
        tool="describe_raster",
        data={"map_name": canonical, "info": info},
    )
    cache[cache_key] = result
    return result


# --------------------------------------------------------------------------
# Autonomous pipeline
# --------------------------------------------------------------------------


def _contains_grass_tools_script(text: str) -> bool:
    return "from grass.tools import Tools" in (text or "")


def _is_valid_code(code: str) -> bool:
    if not code or not code.strip():
        return False
    if "grass.tools" not in code and "Tools" not in code:
        return False
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


def _message_token_estimate(messages: list[dict]) -> int:
    text = "\n".join(
        str(message.get("content", "") or "")
        for message in messages
        if isinstance(message, dict)
    )
    return estimate_tokens(text)


class AutonomousPipeline:
    """Bounded Attempt-1 ReAct loop with a clean ``manual-kb`` fallback."""

    def __init__(
        self,
        generator=None,
        provider=None,
        retriever=None,
        config=None,
        dataset_project=None,
        inventory=None,
        grass_bin: str = "grass",
        max_tool_calls: int | None = None,
        tool_timeout_s: float | None = None,
        cache=None,
        seeded: bool | None = None,
    ):
        self.generator = generator
        self.provider = provider or getattr(generator, "provider", None)
        self.retriever = retriever or getattr(generator, "retriever", None)
        self.config = config or getattr(generator, "config", None)
        self.seeded = (
            bool(seeded)
            if seeded is not None
            else getattr(self.config, "pipeline", "autonomous")
            == "seeded-autonomous"
        )
        self.dataset_project = dataset_project
        self.inventory = inventory
        self.grass_bin = grass_bin
        self.max_tool_calls = int(
            max_tool_calls
            if max_tool_calls is not None
            else getattr(self.config, "max_tool_calls", 6)
        )
        self.tool_timeout_s = float(
            tool_timeout_s
            if tool_timeout_s is not None
            else getattr(self.config, "tool_timeout_s", 15)
        )
        self.num_ctx = int(getattr(self.config, "num_ctx", 8192))
        self.manual_budget = int(
            getattr(self.config, "manual_context_tokens", None)
            or int(0.45 * self.num_ctx)
        )
        self.cache = cache if cache is not None else {}
        self.collected_records: list = []
        self.collected_alternatives: dict[str, list] = {}
        self.rendered_cards: list = []
        self.manual_tokens = 0
        self.manual_omissions: list[str] = []
        self.retrieved_tools: list[str] = []
        self.inspected_maps: list[str] = []
        self.layer_observations: list[str] = []
        self.step0_trace: dict = {}
        self.prefetched_calls: dict[str, int] = {}
        self.last_system_prompt = AUTONOMOUS_SYSTEM_PROMPT
        self.last_user_message = ""
        self.last_response = ""

    # ---------------------------------------------------------------- tools
    def search_modules(self, query, limit=8) -> ToolResult:
        return search_modules(
            query, limit=limit, provider=self.provider, retriever=self.retriever
        )

    def get_manual_card(self, module_name) -> ToolResult:
        result = get_manual_card(
            module_name,
            retriever=self.retriever,
            provider=self.provider,
            budget=self.manual_budget,
            num_ctx=self.num_ctx,
            collected_records=self.collected_records,
            collected_alternatives=self.collected_alternatives,
            doc_sections=getattr(self.config, "doc_sections", "all"),
        )
        if result.status == "ok":
            record = result.data.get("record")
            if record is not None and record.name not in {
                _tool_doc_name(existing) for existing in self.collected_records
            }:
                self.collected_records.append(record)
            self.collected_alternatives.update(
                {
                    name: alternatives
                    for name, alternatives in result.data.get("alternatives", {}).items()
                }
            )
            card = result.data.get("card")
            if card is not None:
                if card.tool not in {getattr(c, "tool", "") for c in self.rendered_cards}:
                    self.rendered_cards.append(card)
            if record is not None and record.name not in self.retrieved_tools:
                self.retrieved_tools.append(record.name)
            self.manual_tokens = int(result.data.get("manual_tokens", self.manual_tokens) or 0)
            self.manual_omissions = list(result.data.get("manual_omissions", self.manual_omissions) or [])
        return result

    def describe_vector(self, map_name) -> ToolResult:
        result = describe_vector(
            map_name,
            inventory=self.inventory,
            dataset_project=self.dataset_project,
            grass_bin=self.grass_bin,
            tool_timeout_s=self.tool_timeout_s,
            cache=self.cache,
        )
        self._record_layer(result)
        return result

    def describe_raster(self, map_name) -> ToolResult:
        result = describe_raster(
            map_name,
            inventory=self.inventory,
            dataset_project=self.dataset_project,
            grass_bin=self.grass_bin,
            tool_timeout_s=self.tool_timeout_s,
            cache=self.cache,
        )
        self._record_layer(result)
        return result

    def _record_layer(self, result: ToolResult) -> None:
        if result.status != "ok":
            return
        name = str(result.data.get("map_name", "") or "").strip()
        if name and name not in self.inspected_maps:
            self.inspected_maps.append(name)
        if result.observation and result.observation not in self.layer_observations:
            self.layer_observations.append(result.observation)

    # ------------------------------------------------------------- Step 0
    def _detect_layer_names(self, request: str) -> list[str]:
        """Find dataset layers mentioned by the prompt, conservatively.

        Exact names, underscore-to-space forms, singular/plural variants, and a
        small explicit alias table are matched. No fuzzy edit distance is used:
        a wrong layer inspection is worse than a missing one.
        """
        if self.inventory is None or self.inventory.is_empty():
            return []
        rasters = tuple(self.inventory.rasters)
        vectors = tuple(self.inventory.vectors)
        all_names = tuple(rasters) + tuple(vectors)
        available = set(all_names)
        text = (request or "").lower()
        if not text.strip():
            return []

        matched: list[str] = []

        def add(name: str) -> None:
            if name in available and name not in matched:
                matched.append(name)

        for name in all_names:
            lowered = name.lower()
            variants = [lowered]
            if "_" in lowered:
                variants.append(lowered.replace("_", " "))
            if lowered.endswith("s"):
                variants.append(lowered[:-1])
            else:
                variants.append(lowered + "s")
            for variant in variants:
                if re.search(
                    rf"(?<![\w]){re.escape(variant)}(?![\w])", text
                ):
                    add(name)
                    break

        for phrase, candidates in _LAYER_ALIASES.items():
            if re.search(rf"(?<![\w]){re.escape(phrase)}(?![\w])", text):
                for candidate in candidates:
                    add(candidate)
        return matched

    def _layer_kinds(self, name: str, request: str) -> tuple[str, ...]:
        """Return which inspector(s) apply when a name exists as both types."""
        rasters = set(_available(self.inventory, "rasters"))
        vectors = set(_available(self.inventory, "vectors"))
        in_raster = name in rasters
        in_vector = name in vectors
        if in_raster and not in_vector:
            return ("raster",)
        if in_vector and not in_raster:
            return ("vector",)
        if not (in_raster or in_vector):
            return ()
        text = (request or "").lower()
        vector_cues = (
            "polygon",
            "polygons",
            "vector",
            "attribute",
            "column",
            "feature",
            "features",
            "area",
        )
        raster_cues = ("raster", "cell", "cells", "pixel", "pixels")
        vector_score = sum(1 for cue in vector_cues if cue in text)
        raster_score = sum(1 for cue in raster_cues if cue in text)
        if vector_score > raster_score:
            return ("vector",)
        if raster_score > vector_score:
            return ("raster",)
        return ("raster", "vector")

    def _seed_step0(self, request: str) -> None:
        """Retrieve cards and inspect mentioned layers before Turn 1."""
        trace: dict = {
            "cards": [],
            "retrieved_cards": [],
            "layers": [],
            "matched_layers": [],
            "manual_tokens": 0,
            "omissions": [],
        }
        if self.retriever is not None and self.provider is not None:
            docs: list = []
            try:
                embedding = self.provider.generate_embeddings(request)
                k = int(getattr(self.config, "rag_top_k", 5) or 5)
                docs = list(self.retriever.retrieve(request, embedding, k=k))
            except Exception:  # noqa: BLE001 - seeding is best effort
                docs = []
            if docs:
                for doc in docs:
                    if doc.name not in {
                        _tool_doc_name(existing)
                        for existing in self.collected_records
                    }:
                        self.collected_records.append(doc)
                    if doc.name not in self.collected_alternatives:
                        try:
                            self.collected_alternatives[doc.name] = (
                                family_alternatives(
                                    doc.name, self.retriever, limit=2
                                )
                            )
                        except Exception:  # noqa: BLE001 - optional prose
                            self.collected_alternatives[doc.name] = []
                rendered = None
                try:
                    rendered = render_manual_cards(
                        docs,
                        budget=self.manual_budget,
                        num_ctx=self.num_ctx,
                        alternatives=self.collected_alternatives,
                        doc_sections=getattr(self.config, "doc_sections", "all"),
                    )
                except ManualBudgetExceeded:
                    try:
                        rendered = render_manual_cards(
                            docs[:1],
                            budget=self.manual_budget,
                            num_ctx=self.num_ctx,
                            alternatives=self.collected_alternatives,
                            doc_sections=getattr(self.config, "doc_sections", "all"),
                        )
                    except ManualBudgetExceeded:
                        rendered = None
                except Exception:  # noqa: BLE001 - seeding is best effort
                    rendered = None
                trace["retrieved_cards"] = [doc.name for doc in docs]
                if rendered is not None:
                    self.rendered_cards = list(rendered.cards)
                    self.manual_tokens = int(rendered.tokens or 0)
                    self.manual_omissions = list(rendered.omissions or [])
                    self.retrieved_tools = [doc.name for doc in docs]
                    trace["cards"] = [
                        card.tool for card in rendered.cards
                    ]
                    trace["manual_tokens"] = self.manual_tokens
                    trace["omissions"] = list(self.manual_omissions)
                    for card in rendered.cards:
                        self.prefetched_calls[
                            _canonical_key(
                                "get_manual_card", {"module_name": card.tool}
                            )
                        ] = 0

        matched = self._detect_layer_names(request)
        trace["matched_layers"] = list(matched)
        inspected: list[str] = []
        for name in matched:
            kinds = self._layer_kinds(name, request)
            for kind in kinds:
                if kind == "raster":
                    result = self.describe_raster(name)
                    tool = "describe_raster"
                else:
                    result = self.describe_vector(name)
                    tool = "describe_vector"
                self.prefetched_calls[
                    _canonical_key(tool, {"map_name": name})
                ] = 0
                self.prefetched_calls[
                    _canonical_key(tool, {"map_name": f"{name}@PERMANENT"})
                ] = 0
                if result.status == "ok" and name not in inspected:
                    inspected.append(name)
        trace["layers"] = inspected
        self.step0_trace = trace

    def _step0_prompt_blocks(self) -> str:
        if not self.seeded:
            return ""
        blocks: list[str] = []
        card_texts = [
            getattr(card, "rendered", "") or str(card)
            for card in self.rendered_cards
        ]
        card_text = "\n\n".join(text for text in card_texts if text)
        if card_text.strip():
            blocks.append(
                "### Pre-fetched Manual Cards (authoritative)\n\n"
                + card_text.strip()
            )
        if self.layer_observations:
            blocks.append(
                "### Pre-inspected Layer Metadata (authoritative)\n\n"
                + "\n\n".join(self.layer_observations)
            )

        card_names = [
            str(getattr(card, "tool", "") or "")
            for card in self.rendered_cards
            if getattr(card, "tool", "")
        ]
        layer_names = [
            str(name) for name in (self.step0_trace.get("layers") or []) if name
        ]
        if card_names or layer_names:
            notice = ["### Already Injected in Step 0 — do not re-query"]
            if card_names:
                notice.append(
                    "Manual cards already provided: " + ", ".join(card_names) + "."
                )
            if layer_names:
                notice.append(
                    "Layer metadata already provided: " + ", ".join(layer_names) + "."
                )
            notice.append(
                "Do NOT call get_manual_card for any module listed above, and do "
                "NOT call describe_vector or describe_raster for any layer listed "
                "above; their authoritative documentation is already in this prompt."
            )
            blocks.append("\n".join(notice))

        if not blocks:
            return ""
        return "\n\n".join(blocks) + "\n\n"

    def dispatch(self, turn: int, name: str, arguments: dict) -> ToolCallRecord:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except (TypeError, ValueError):
                arguments = {}
        args = dict(arguments or {})
        canonical = _canonical_key(name, args)
        if name not in TOOL_ALLOWLIST:
            result = ToolResult(
                status="unknown_tool",
                observation=UNKNOWN_TOOL_MESSAGE.format(name=name),
                tool=name,
            )
        elif name == "search_modules":
            result = self.search_modules(args.get("query", ""), limit=args.get("limit", 8))
        elif name == "get_manual_card":
            result = self.get_manual_card(args.get("module_name", ""))
        elif name == "describe_vector":
            result = self.describe_vector(args.get("map_name", ""))
        else:
            result = self.describe_raster(args.get("map_name", ""))
        return ToolCallRecord(
            turn=turn,
            tool=name,
            args=args,
            canonical_key=canonical,
            status=result.status,
            observation=result.observation,
            tokens=result.tokens,
            cached=result.cached or None,
        )

    # -------------------------------------------------------------- provider
    def _chat_tools(self, messages, tools):
        method = getattr(self.provider, "chat_with_tools", None)
        if method is not None:
            try:
                return method(messages, tools=tools)
            except TypeError:
                try:
                    return method(messages)
                except TypeError:
                    pass
        if hasattr(self.provider, "chat_with_stats"):
            text, stats = self.provider.chat_with_stats(messages)
        else:
            text = self.provider.chat(messages)
            stats = getattr(self.provider, "last_stats", {}) or {}
        calls = [] if _contains_grass_tools_script(text) else parse_text_tool_calls(text)
        return text, calls, stats

    def _chat_synthesis(self, messages):
        if hasattr(self.provider, "chat_with_stats"):
            return self.provider.chat_with_stats(messages)
        text = self.provider.chat(messages)
        return text, getattr(self.provider, "last_stats", {}) or {}

    # -------------------------------------------------------------- result
    def _build_result(
        self,
        *,
        code: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        react_turns: int,
        tool_records: list[ToolCallRecord],
        duplicate_tool_calls: int,
        react_prompt_tokens: int,
        react_completion_tokens: int,
        autonomous_fallback: bool = False,
        fallback_reason: str = "",
        manual_cards=None,
        manual_tokens: int | None = None,
        manual_omissions=None,
        retrieved_docs=None,
    ):
        from code_generator import PipelineGenerationResult

        summaries = [record.summary() for record in tool_records]
        layer_metadata_block = "\n\n".join(self.layer_observations)
        tool_call_count = len(tool_records)
        trace = {
            "pipeline": getattr(self.config, "pipeline", "autonomous"),
            "seeded": bool(self.seeded),
            "max_tool_calls": self.max_tool_calls,
            "react_turns": react_turns,
            "tool_call_count": tool_call_count,
            "duplicate_tool_calls": duplicate_tool_calls,
            "inspected_maps": list(self.inspected_maps),
            "retrieved_tools": list(self.retrieved_tools),
            "manual_tokens": int(
                self.manual_tokens if manual_tokens is None else manual_tokens
            ),
            "manual_omissions": list(
                self.manual_omissions if manual_omissions is None else manual_omissions
            ),
            "react_prompt_tokens": int(react_prompt_tokens),
            "react_completion_tokens": int(react_completion_tokens),
            "synthesis_prompt_tokens": int(prompt_tokens),
            "synthesis_completion_tokens": int(completion_tokens),
            "autonomous_fallback": bool(autonomous_fallback),
            "fallback_reason": fallback_reason or "",
            "step0": dict(self.step0_trace),
            "tool_calls": [record.to_dict() for record in tool_records],
        }
        return PipelineGenerationResult(
            code=code,
            prompt_tokens=int(prompt_tokens),
            completion_tokens=int(completion_tokens),
            manual_cards=list(
                manual_cards if manual_cards is not None else self.rendered_cards
            ),
            manual_tokens=int(
                self.manual_tokens if manual_tokens is None else manual_tokens
            ),
            manual_omissions=list(
                self.manual_omissions if manual_omissions is None else manual_omissions
            ),
            retrieved_docs=list(retrieved_docs or self.collected_records),
            react_turns=int(react_turns),
            tool_calls=summaries,
            tool_call_count=tool_call_count,
            duplicate_tool_calls=int(duplicate_tool_calls),
            inspected_maps=list(self.inspected_maps),
            layer_metadata_block=layer_metadata_block,
            autonomous_fallback=bool(autonomous_fallback),
            fallback_reason=fallback_reason or "",
            react_prompt_tokens=int(react_prompt_tokens),
            react_completion_tokens=int(react_completion_tokens),
            react_trace=trace,
        )

    # --------------------------------------------------------------- fallback
    def _manual_kb_fallback(
        self,
        request: str,
        inventory_block: str,
        *,
        reason: str,
        react_turns: int,
        tool_records: list[ToolCallRecord],
        duplicate_tool_calls: int,
        react_prompt_tokens: int,
        react_completion_tokens: int,
    ):
        records = list(self.collected_records)
        if not records and self.retriever is not None and self.provider is not None:
            try:
                embedding = self.provider.generate_embeddings(request)
                records = list(
                    self.retriever.retrieve(
                        request, embedding, k=getattr(self.config, "rag_top_k", 5)
                    )
                )
            except Exception:  # noqa: BLE001 - fallback must remain clean
                records = []

        rendered = None
        if records:
            try:
                rendered = render_manual_cards(
                    records,
                    budget=self.manual_budget,
                    num_ctx=self.num_ctx,
                    alternatives=self.collected_alternatives,
                    doc_sections=getattr(self.config, "doc_sections", "all"),
                )
            except ManualBudgetExceeded:
                try:
                    rendered = render_manual_cards(
                        records[:1],
                        budget=self.manual_budget,
                        num_ctx=self.num_ctx,
                        alternatives=self.collected_alternatives,
                        doc_sections=getattr(self.config, "doc_sections", "all"),
                    )
                except ManualBudgetExceeded:
                    rendered = None

        context = rendered.text if rendered is not None else ""
        grounding = f"{inventory_block}\n\n" if inventory_block.strip() else ""
        layer_block = ""
        if self.layer_observations:
            layer_block = (
                "### Inspected Layer Metadata (authoritative)\n\n"
                + "\n\n".join(self.layer_observations)
                + "\n\n"
            )
        user_message = (
            "Relevant GRASS tools manual cards (authoritative; use flags and "
            "parameter names exactly as documented):\n\n"
            f"{context}\n\n"
            f"{grounding}"
            f"{layer_block}"
            f"Task: {request}\n\nGenerate the Python script:"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]
        self.last_system_prompt = SYSTEM_PROMPT
        self.last_user_message = user_message

        prompt_tokens = completion_tokens = 0
        code = ""
        try:
            text, stats = self._chat_synthesis(messages)
            self.last_response = text
            prompt_tokens = int((stats or {}).get("prompt_tokens", 0) or 0)
            completion_tokens = int((stats or {}).get("completion_tokens", 0) or 0)
            code = normalize_dotted_calls(extract_python_code(text))
        except TimeoutError:
            reason = "provider_timeout"
        except Exception:  # noqa: BLE001 - fallback is the terminal safety net
            reason = reason or "provider_tool_error"

        cards = list(rendered.cards) if rendered is not None else []
        return self._build_result(
            code=code,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            react_turns=react_turns,
            tool_records=tool_records,
            duplicate_tool_calls=duplicate_tool_calls,
            react_prompt_tokens=react_prompt_tokens,
            react_completion_tokens=react_completion_tokens,
            autonomous_fallback=True,
            fallback_reason=reason,
            manual_cards=cards,
            manual_tokens=rendered.tokens if rendered is not None else 0,
            manual_omissions=rendered.omissions if rendered is not None else [],
            retrieved_docs=records,
        )

    # --------------------------------------------------------------- generate
    def _reset_attempt_state(self) -> None:
        """Each case starts with zero cards, maps, and tool telemetry."""
        self.collected_records = []
        self.collected_alternatives = {}
        self.rendered_cards = []
        self.manual_tokens = 0
        self.manual_omissions = []
        self.retrieved_tools = []
        self.inspected_maps = []
        self.layer_observations = []
        self.step0_trace = {}
        self.prefetched_calls = {}
        self.last_response = ""

    def generate(
        self,
        request: str,
        inventory_block: str = "",
        inventory=None,
    ):
        """Run Attempt 1's bounded ReAct loop and return a generation result."""
        self._reset_attempt_state()
        if inventory is not None:
            self.inventory = inventory
        block = (inventory_block or "").strip()
        if not block and self.inventory is not None:
            try:
                block = self.inventory.format_block()
            except Exception:  # noqa: BLE001 - grounding is an enhancement
                block = ""

        if self.seeded:
            self._seed_step0(request)

        grounding = f"{block}\n\n" if block.strip() else ""
        seeded_blocks = self._step0_prompt_blocks()
        user_message = (
            f"{grounding}{seeded_blocks}Task: {request}\n\n"
            "Inspect any needed dataset layers or GRASS module manual cards "
            "using the provided tools, then generate the complete Python script:"
        )
        self.last_system_prompt = AUTONOMOUS_SYSTEM_PROMPT
        self.last_user_message = user_message
        messages: list[dict] = [
            {"role": "system", "content": AUTONOMOUS_SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ]

        max_tool_calls = max(1, int(self.max_tool_calls))
        max_react_turns = max_tool_calls + 2
        tool_records: list[ToolCallRecord] = []
        seen_calls: dict[str, int] = dict(self.prefetched_calls)
        tool_call_count = 0
        duplicate_tool_calls = 0
        consecutive_duplicates = 0
        no_progress = 0
        react_turns = 0
        react_prompt_tokens = 0
        react_completion_tokens = 0
        stop_reason = ""

        while react_turns < max_react_turns:
            react_turns += 1
            try:
                content, calls, stats = self._chat_tools(messages, TOOL_SCHEMAS)
            except TimeoutError:
                stop_reason = "provider_timeout"
                break
            except Exception:  # noqa: BLE001 - provider tool errors fall back
                stop_reason = "provider_tool_error"
                break

            prompt_tokens = int((stats or {}).get("prompt_tokens", 0) or 0)
            completion_tokens = int((stats or {}).get("completion_tokens", 0) or 0)
            react_prompt_tokens += prompt_tokens
            react_completion_tokens += completion_tokens
            self.last_response = content

            if not calls:
                code = normalize_dotted_calls(extract_python_code(content))
                if _is_valid_code(code):
                    return self._build_result(
                        code=code,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        react_turns=react_turns,
                        tool_records=tool_records,
                        duplicate_tool_calls=duplicate_tool_calls,
                        react_prompt_tokens=react_prompt_tokens - prompt_tokens,
                        react_completion_tokens=(
                            react_completion_tokens - completion_tokens
                        ),
                    )
                no_progress += 1
                if no_progress >= 2:
                    stop_reason = "no_progress_stall"
                    break
                messages.append({"role": "assistant", "content": content})
                continue

            no_progress = 0
            # Never announce a tool call the budget cannot answer: OpenAI
            # requires every assistant tool_call to have a matching tool
            # message before the next request.
            processable = calls[
                : max(0, max_tool_calls - tool_call_count)
            ]
            if content or any(call.id for call in processable):
                assistant_message = {
                    "role": "assistant",
                    "content": content or "",
                }
                native_calls = [call for call in processable if call.id]
                if native_calls:
                    assistant_message["tool_calls"] = [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": json.dumps(call.arguments),
                            },
                        }
                        for call in native_calls
                    ]
                messages.append(assistant_message)

            budget_exhausted = len(processable) < len(calls)
            for call in processable:
                name = str(call.name or "").strip()
                arguments = dict(call.arguments or {})
                canonical = _canonical_key(name, arguments)
                tool_call_count += 1
                if canonical in seen_calls:
                    duplicate_tool_calls += 1
                    consecutive_duplicates += 1
                    previous_turn = seen_calls[canonical]
                    where = (
                        "pre-fetched in Step 0"
                        if previous_turn == 0
                        else f"called in turn {previous_turn}"
                    )
                    observation = (
                        f"Duplicate tool call rejected: {name}"
                        f"({json.dumps(arguments, sort_keys=True)}) was already "
                        f"{where}. Refer to the earlier result above or emit the "
                        "final executable Python script now."
                    )
                    record = ToolCallRecord(
                        turn=react_turns,
                        tool=name,
                        args=arguments,
                        canonical_key=canonical,
                        status="duplicate",
                        observation=observation,
                        tokens=estimate_tokens(observation),
                    )
                else:
                    seen_calls[canonical] = react_turns
                    consecutive_duplicates = 0
                    record = self.dispatch(react_turns, name, arguments)
                tool_records.append(record)
                tool_message = {
                    "role": "tool",
                    "name": name,
                    "content": record.observation,
                }
                if call.id:
                    tool_message["tool_call_id"] = call.id
                messages.append(tool_message)
                if record.status == "budget_exceeded":
                    stop_reason = "manual_budget_exhausted"
                    break
                if consecutive_duplicates >= 2:
                    stop_reason = "consecutive_duplicate_tool_calls"
                    break

            if stop_reason:
                break
            if budget_exhausted or tool_call_count >= max_tool_calls:
                stop_reason = "max_tool_calls_exhausted_without_code"
                break
            if (
                _message_token_estimate(messages) + react_prompt_tokens
                > int(0.85 * self.num_ctx)
            ):
                stop_reason = "no_progress_stall"
                break
        else:
            stop_reason = "no_progress_stall"

        if stop_reason in {"no_progress_stall", "provider_timeout", "provider_tool_error"}:
            return self._manual_kb_fallback(
                request,
                block,
                reason=stop_reason,
                react_turns=react_turns,
                tool_records=tool_records,
                duplicate_tool_calls=duplicate_tool_calls,
                react_prompt_tokens=react_prompt_tokens,
                react_completion_tokens=react_completion_tokens,
            )

        # Final tool-free synthesis turn.
        if react_turns >= max_react_turns:
            return self._manual_kb_fallback(
                request,
                block,
                reason=stop_reason or "no_progress_stall",
                react_turns=react_turns,
                tool_records=tool_records,
                duplicate_tool_calls=duplicate_tool_calls,
                react_prompt_tokens=react_prompt_tokens,
                react_completion_tokens=react_completion_tokens,
            )

        messages.append(
            {
                "role": "user",
                "content": (
                    "Tool budget reached. Emit ONLY the executable grass.tools "
                    "Python script now."
                ),
            }
        )
        react_turns += 1
        try:
            text, stats = self._chat_synthesis(messages)
        except TimeoutError:
            return self._manual_kb_fallback(
                request,
                block,
                reason="provider_timeout",
                react_turns=react_turns,
                tool_records=tool_records,
                duplicate_tool_calls=duplicate_tool_calls,
                react_prompt_tokens=react_prompt_tokens,
                react_completion_tokens=react_completion_tokens,
            )
        except Exception:  # noqa: BLE001 - treat as a clean synthesis failure
            text, stats = "", {}

        self.last_response = text
        prompt_tokens = int((stats or {}).get("prompt_tokens", 0) or 0)
        completion_tokens = int((stats or {}).get("completion_tokens", 0) or 0)
        code = normalize_dotted_calls(extract_python_code(text))
        if _is_valid_code(code):
            return self._build_result(
                code=code,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                react_turns=react_turns,
                tool_records=tool_records,
                duplicate_tool_calls=duplicate_tool_calls,
                react_prompt_tokens=react_prompt_tokens,
                react_completion_tokens=react_completion_tokens,
            )

        reason = stop_reason or "empty_or_invalid_synthesis"
        if reason == "max_tool_calls_exhausted_without_code":
            reason = "max_tool_calls_exhausted_without_code"
        elif reason == "consecutive_duplicate_tool_calls":
            reason = "consecutive_duplicate_tool_calls"
        else:
            reason = "empty_or_invalid_synthesis"
        return self._manual_kb_fallback(
            request,
            block,
            reason=reason,
            react_turns=react_turns,
            tool_records=tool_records,
            duplicate_tool_calls=duplicate_tool_calls,
            react_prompt_tokens=react_prompt_tokens,
            react_completion_tokens=react_completion_tokens,
        )
