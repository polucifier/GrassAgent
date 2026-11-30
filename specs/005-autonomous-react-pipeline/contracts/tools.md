# Contract: Read-Only Interactive Tools (`grass_agent/autonomous.py`)

**Date**: 2026-11-30 | **Plan**: [../plan.md](../plan.md) | **Data model**: [../data-model.md](../data-model.md)

Normative specification for the four read-only, deterministic, offline tools exposed to the model during the `--pipeline autonomous` pre-synthesis ReAct loop.

## 1. Allowlist and Dispatch Contract

Only four tools exist in the ReAct environment:
1. `search_modules(query, limit=8)`
2. `get_manual_card(module_name)`
3. `describe_vector(map_name)`
4. `describe_raster(map_name)`

Any tool call naming a function outside this allowlist is never executed; it returns a structured observation with `status="unknown_tool"`:
```text
Error: Unknown tool '<name>'. Allowed read-only tools are: search_modules, get_manual_card, describe_vector, describe_raster.
```

---

## 2. Tool 1: `search_modules(query, limit=8)`

### JSON Schema Definition (for Ollama `tools`)
```json
{
  "type": "function",
  "function": {
    "name": "search_modules",
    "description": "Hybrid search over the local offline GRASS 8.5 knowledge base to discover candidate GRASS modules for a geospatial operation.",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {
          "type": "string",
          "description": "Keywords or natural-language description of the geospatial operation (e.g., 'reclassify floating point raster', 'snap clean vector duplicates')."
        },
        "limit": {
          "type": "integer",
          "description": "Maximum number of candidate modules to return (1-12, default 8)."
        }
      },
      "required": ["query"]
    }
  }
}
```

### Normalization & Execution Rules
- `query`: stripped string. If empty after stripping, return `status="invalid_args"` with `"Error: search_modules requires a non-empty 'query' string."` without calling embeddings.
- `limit`: coerced to `int` (default `8`) and clamped deterministically to `min(12, max(1, limit))`.
- Calls `provider.generate_embeddings(query)` and `retriever.retrieve(query, embedding, k=limit)` directly (`rag_retriever.py`).
- Returns `status="ok"` with a compact numbered summary of each matched `ToolDoc` (canonical module name, `grass.tools` method name, signature summary, and one-line description, plus any `TOOL_FAMILIES` alternatives note).

### Observation Format
```text
Found 4 matching GRASS modules for query "reclassify floating point raster":
1. r.reclass (tools.r_reclass) — Reclassify raster map based on category values. [Note: integer input only; rules file or stream; alternatives: r.recode, r.mapcalc]
2. r.recode (tools.r_recode) — Recodes categorical raster maps using recode rules (supports floating-point FCELL/DCELL input).
3. r.mapcalc (tools.r_mapcalc) — Raster map calculator for expression-based classification.
4. r.Slope.aspect (tools.r_slope_aspect) — Generates raster maps of slope, aspect, curvatures.
Use get_manual_card(module_name="...") to inspect full parameters, flags, closed enums, and NOTES constraints before calling a tool.
```

---

## 3. Tool 2: `get_manual_card(module_name)`

### JSON Schema Definition (for Ollama `tools`)
```json
{
  "type": "function",
  "function": {
    "name": "get_manual_card",
    "description": "Retrieve the authoritative, budgeted GRASS 8.5 ManualCard (grass.tools signature, flags, closed Literal[...] enums, NOTES constraints, examples, and alternatives) for a single module.",
    "parameters": {
      "type": "object",
      "properties": {
        "module_name": {
          "type": "string",
          "description": "GRASS module name in dotted or underscore form (e.g., 'r.recode', 'v.clean', 'r.viewshed', or 'r_recode')."
        }
      },
      "required": ["module_name"]
    }
  }
}
```

### Normalization & Execution Rules
- `module_name`: stripped string, removing any leading `tools.` prefix. Normalizes underscore forms (`v_clean` → `v.clean`, `r_slope_aspect` → `r.slope.aspect`) if direct lookup of `module_name` returns `None`.
- Looks up the module via `retriever.get_manual(canonical_name)` (falling back to `retriever.get_tool(canonical_name)`).
- **If not found**: performs a lexical/hybrid fallback lookup for up to 5 closest real modules and returns `status="not_found"`:
  ```text
  Error: Module 'r.reclassify' not found in the local GRASS 8.5 knowledge base. Closest real modules: r.reclass, r.recode, r.mapcalc, r.rescale.
  ```
- **If found**:
  - Checks cumulative manual-card budget (`manual_context_tokens`, default 45% of `num_ctx`).
  - Builds alternatives via `family_alternatives(record.name, retriever, limit=2)` and `family_note()`.
  - Renders the card via `render_manual_cards` (`grass_agent/manual_context.py`) across the attempt's deduplicated set of requested records so cumulative card tokens stay `<= manual_context_tokens` following the deterministic compaction order (deduplicate → 1 alternative → drop optional prose → fail closed on mandatory overflow).
  - If adding this card's mandatory sections would exceed the remaining `manual_context_tokens` budget, returns `status="budget_exceeded"` advising the model to synthesize code using the cards already retrieved.
  - Otherwise records the rendered `ManualCard` on the attempt and returns `card.rendered` with `status="ok"`.

---

## 4. Tool 3: `describe_vector(map_name)`

### JSON Schema Definition (for Ollama `tools`)
```json
{
  "type": "function",
  "function": {
    "name": "describe_vector",
    "description": "Read-only inspection of a vector map in the active dataset: returns geometry topology counts (v.info -t) and attribute table column names and SQL types (v.info -c).",
    "parameters": {
      "type": "object",
      "properties": {
        "map_name": {
          "type": "string",
          "description": "Name of the vector map in the active dataset (e.g., 'roads', 'streams', 'firestations')."
        }
      },
      "required": ["map_name"]
    }
  }
}
```

### Normalization, Gating & Execution Rules
1. **Name Canonicalization & Upfront Inventory Gating**:
   - Strip whitespace and an optional `@PERMANENT` suffix.
   - If the name is empty, contains `@` (another mapset), `/` or `..`, or is not in `inventory.vectors` (when `inventory` is non-empty): **do not launch GRASS**. Return `status="not_found"`:
     ```text
     Error: Vector map '<raw_name>' not found in dataset inventory. Available vector maps: [bridges, busroute11, firestations, geology, hospitals, lakes,nc_state, railroads, roadsmajor, schools,ilah, streams, streets, urbanarea, zipcodes].
     ```
     (Also notes if `<canonical_name>` exists in `inventory.rasters` instead: `"Note: '<name>' is a RASTER map, not a vector map; use describe_raster(map_name='<name>')."`)
2. **Per-Run Cache Check**:
   - Look up `(str(dataset_project), "vector", canonical_name)` in the run cache. If present, return the cached `VectorLayerMetadata` observation immediately (`cached=True`).
3. **Read-Only Subprocess Execution**:
   - Run `grass --tmp-mapset <dataset_project> --exec v.info -t map=<canonical_name>@PERMANENT` with `timeout=tool_timeout_s` (15s).
   - Run `grass --tmp-mapset <dataset_project> --exec v.info -c map=<canonical_name>@PERMANENT` with `timeout=tool_timeout_s` (15s).
   - Parse key-value topology pairs (`points`, `lines`, `boundaries`, `centroids`, `areas`, `islands`, `primitives`, `map3d`) and `TYPE|NAME` column lines.
   - If `v.info -c` exits non-zero or prints `"Database connection for map <...> is not defined"`, set `columns = []` while keeping the `v.info -t` topology result (`status="ok"`).
   - If `subprocess.TimeoutExpired` occurs, return `status="timeout"` with `"Error: describe_vector('<name>') timed out after 15s."`.
   - Store the result in the per-run cache, append `canonical_name` to `attempt.inspected_maps`, and return the formatted observation.

---

## 5. Tool 4: `describe_raster(map_name)`

### JSON Schema Definition (for Ollama `tools`)
```json
{
  "type": "function",
  "function": {
    "name": "describe_raster",
    "description": "Read-only inspection of a raster map in the active dataset: returns storage data type (CELL integer vs FCELL/DCELL floating-point), spatial resolution/extent (r.info -g), and min/max value range (r.info -r).",
    "parameters": {
      "type": "object",
      "properties": {
        "map_name": {
          "type": "string",
          "description": "Name of the raster map in the active dataset (e.g., 'elevation', 'landuse', 'slope')."
        }
      },
      "required": ["map_name"]
    }
  }
}
```

### Normalization, Gating & Execution Rules
1. **Name Canonicalization & Upfront Inventory Gating**:
   - Strip whitespace and an optional `@PERMANENT` suffix.
   - If the name is empty, contains `@`, `/` or `..`, or is not in `inventory.rasters` (when `inventory` is non-empty): **do not launch GRASS**. Return `status="not_found"` listing available dataset rasters (and noting if the name exists in `inventory.vectors` instead).
2. **Per-Run Cache Check**:
   - Look up `(str(dataset_project), "raster", canonical_name)` in the run cache. If present, return the cached `RasterLayerMetadata` observation immediately (`cached=True`).
3. **Read-Only Subprocess Execution**:
   - Run `grass --tmp-mapset <dataset_project> --exec r.info -g -r map=<canonical_name>@PERMANENT` with `timeout=tool_timeout_s` (15s). (If a GRASS build rejects combined `-g -r`, run `r.info -g` and `r.info -r` sequentially within the 15s budget.)
   - Parse `datatype` (`CELL`, `FCELL`, `DCELL`), `north`, `south`, `east`, `west`, `nsres`, `ewres`, `rows`, `cols`, `min`, and `max`.
   - Include an explicit domain hint in the rendered observation when `datatype in ("FCELL", "DCELL")`:
     `"Storage Type: FCELL (floating-point; integer-only tools like r.reclass require CELL input—use r.recode or r.mapcalc for floating-point rasters)"`
   - Store the result in the per-run cache, append `canonical_name` to `attempt.inspected_maps`, and return the formatted observation with `status="ok"`.
