# Benchmark Prompt Requirements — 40-Case Suite

**Suite:** `benchmarks/benchmark_prompts_40.json`  
**Suite SHA-256:** `fd502f40b9420f081adf99662e7da4c8a59e6a0a77635e2004234dc448af5e51`  
**Dataset:** `nc_basic_spm_grass7` (GRASS 8.5.0)  
**Verification date:** 2026-12-01

This document records the mandatory prompt/assertion requirements for every
case in the 40-case evaluation suite and the per-case verification result.
Model comparison results must not be quoted for this suite until the
verification below passes and a fresh calibration is run against the current
suite hash.

## Requirements

1. **Zero tool-name leakage.** User-facing prompt text never names GRASS CLI
   modules (`v.buffer`, `r.slope.aspect`, `r.watershed`, `r.reclass`) or
   `grass.tools` method names (`r_slope_aspect`). Module identifiers appear
   only in `expected_tools` metadata.
2. **Natural phrasing.** Prompts contain no harness or region directives
   (for example “Do not change the computational region”). Region isolation via
   `with grass.script.RegionManager():` lives only in the system prompt and is
   audited by the WIND SHA-256 check.
3. **Zero oracle/assertion leakage.** Prompts do not leak expected summary
   numbers (`mean`, `min`, `max`, `feature_count`, `n`) or reference-script
   implementation hints.
4. **Grounded dataset and staged auxiliary inputs.** Every referenced input
   layer exists in `nc_basic_spm_grass7`, or the external file is declared in
   `auxiliary_inputs` and staged before execution.
5. **Deterministic `bench_*` output naming.** Every expected output layer is
   explicitly named with the `bench_` prefix in both the prompt and the
   `outputs`/`assertions` declarations.
6. **Persistent map outputs only.** Every task creates at least one persistent
   raster or vector map. No `d.*` display commands or stdout-only queries.
7. **Room for valid alternative solutions.** Multi-option tool paths use nested
   alternatives in `expected_tools`; ambiguous natural layer references use
   `any_of` assertions; reference mean assertions use 0.01–0.05 tolerance and
   only where backed by a reviewed reference script.
8. **Suite metadata and validator compliance.** IDs are sequential
   (`bench_tc_01`–`bench_tc_40`), `tier` and `category` are populated, and
   `--validate-pilot` passes with zero errors.

## Verification results

| Check | Result |
|---|---|
| Tool-name leakage in prompts | ✅ 0 occurrences |
| Region/harness directives in prompts | ✅ 0 occurrences |
| Prompt/assertion oracle leakage | ✅ none; task thresholds only |
| Referenced layers grounded or staged | ✅ all 40 |
| `bench_*` output naming | ✅ all 40 |
| Persistent outputs only | ✅ all 40 |
| Alternative paths / `any_of` schemas | ✅ where applicable |
| Sequential IDs | ✅ `bench_tc_01`–`bench_tc_40` |
| Tier/category populated | ✅ 22 Tier 1, 18 Tier 2 |
| `--validate-pilot` | ✅ `Suite validation: OK` |
| Leakage audit (`scripts/audit_leakage.py`) | ✅ 0 potential leaks; mean Jaccard 0.137, max 0.286 |

## Per-case verification

Legend: ✅ pass; `n/a` not applicable because the task has one natural tool
path. “Grounding” lists the dataset layers referenced by the prompt or the
staged auxiliary file.

| Case | Tool names | Natural | Oracle | Grounding | `bench_*` | Persistent | Alternatives | Metadata |
|---|---|---|---|---|---|---|---|---|
| `bench_tc_01` | ✅ | ✅ | ✅ | `streams` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_02` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_03` | ✅ | ✅ | ✅ | `roads.shp` (aux) | ✅ | ✅ | ✅ `v.import`/`v.in.ogr` | ✅ |
| `bench_tc_04` | ✅ | ✅ | ✅ | `boundary_region` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_05` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_06` | ✅ | ✅ | ✅ | `streams` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_07` | ✅ | ✅ | ✅ | `boundary.shp` (aux), `elevation` | ✅ | ✅ | ✅ `v.import`/`v.in.ogr` | ✅ |
| `bench_tc_08` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a; region-sensitive mean removed | ✅ |
| `bench_tc_09` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_10` | ✅ | ✅ | ✅ | `geology`, `boundary_region` | ✅ | ✅ | ✅ `v.overlay`/`v.clip` | ✅ |
| `bench_tc_11` | ✅ | ✅ | ✅ | `points.geojson` (aux) | ✅ | ✅ | ✅ `v.import`/`v.in.ogr` | ✅ |
| `bench_tc_12` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_13` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_14` | ✅ | ✅ | ✅ | `roadsmajor` / `streets` | ✅ | ✅ | ✅ `any_of` `ROAD_NAME`/`STNAME` | ✅ |
| `bench_tc_15` | ✅ | ✅ | ✅ | `geology` | ✅ | ✅ | ✅ single valid path (`v.to.db`) | ✅ |
| `bench_tc_16` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_17` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_18` | ✅ | ✅ | ✅ | `geology` (`GEO_NAME`) | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_19` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_20` | ✅ | ✅ | ✅ | `landuse` | ✅ | ✅ | ✅ `r.reclass`/`r.recode` | ✅ |
| `bench_tc_21` | ✅ | ✅ | ✅ | `lakes` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_22` | ✅ | ✅ | ✅ | `roadsmajor` / `streets` | ✅ | ✅ | ✅ `v.extract`/`v.select`; `any_of` columns | ✅ |
| `bench_tc_23` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_24` | ✅ | ✅ | ✅ | `lakes` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_25` | ✅ | ✅ | ✅ | `geology` | ✅ | ✅ | ✅ `v.copy`/`g.copy` | ✅ |
| `bench_tc_26` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a; task threshold only | ✅ |
| `bench_tc_27` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_28` | ✅ | ✅ | ✅ | `geology` | ✅ | ✅ | ✅ single valid path (`v.to.db`) | ✅ |
| `bench_tc_29` | ✅ | ✅ | ✅ | `schools.shp` (aux) | ✅ | ✅ | ✅ `v.import`/`v.in.ogr` | ✅ |
| `bench_tc_30` | ✅ | ✅ | ✅ | `geology` (`GEO_NAME`) | ✅ | ✅ | ✅ `v.extract`/`v.select` | ✅ |
| `bench_tc_31` | ✅ | ✅ | ✅ | `hospitals` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_32` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ `r.reclass`/`r.recode` | ✅ |
| `bench_tc_33` | ✅ | ✅ | ✅ | `hospitals` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_34` | ✅ | ✅ | ✅ | `geology`, `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_35` | ✅ | ✅ | ✅ | `elev_points` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_36` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_37` | ✅ | ✅ | ✅ | `elevation` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_38` | ✅ | ✅ | ✅ | `schools`, `hospitals` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_39` | ✅ | ✅ | ✅ | `lakes` | ✅ | ✅ | ✅ n/a | ✅ |
| `bench_tc_40` | ✅ | ✅ | ✅ | `lakes` | ✅ | ✅ | ✅ n/a | ✅ |

## Changes applied during this audit

- Removed module names from `bench_tc_15` and `bench_tc_28` prompts; both now
  use natural attribute language and retain `v.to.db` only in `expected_tools`.
- Removed the region directives from `bench_tc_08` and `bench_tc_26`.
- Replaced the `bench_tc_26` accumulation threshold `1000` with a threshold
  valid under the dataset’s default region (`20`).
- Removed the region-sensitive `mean` assertion from `bench_tc_08`; the case
  retains `non_null_count` and `value_range` structural checks.
- Rephrased `bench_tc_35` to avoid a verbatim knowledge-base/manual phrase.
- Added nested alternatives for `bench_tc_20`, `bench_tc_22`,
  `bench_tc_25`, `bench_tc_30`, and `bench_tc_32`. Existing nested alternatives
  for `bench_tc_03`, `bench_tc_07`, `bench_tc_10`, `bench_tc_11`, and
  `bench_tc_29`, and existing `any_of` checks for `bench_tc_14` and
  `bench_tc_22`, were retained.

## Notes and residual observations

- The provisioned dataset exposes the road vector as `streets`, not
  `streets_wake`. Road cases use the natural phrase “road network” and the
  `any_of` assertions accept either `ROAD_NAME` (`roadsmajor`) or `STNAME`
  (`streets`).
- Task parameters such as “150 meters”, “200 meters”, “315 degrees”, or
  “accumulation exceeds 20” are part of the natural task specification, not
  leaked assertion summaries.
- `bench_tc_20` uses `r.reclass`, which can create a `reclassed_to` sidecar in
  PERMANENT on writable datasets. The harness applies the recursive PERMANENT
  write guard so this does not mutate the dataset; the WIND check remains
  independent.
- Earlier calibration runs were produced against earlier prompt revisions.
  They are not comparable to the current suite hash and must be rerun after
  this audit.

## Validation commands

```bash
.venv/bin/python -m benchmarks.run_gate3 \
  -s benchmarks/benchmark_prompts_40.json \
  --expectations benchmarks/benchmark_expectations_40.json \
  --validate-pilot
```

```bash
.venv/bin/python scripts/audit_leakage.py \
  --suites benchmarks/benchmark_prompts_40.json \
  --output /tmp/leakage_40.md
```

Last verified output:

```text
Cases: 40 (tier1=22, tier2=18)
Multi-step/mixed: 16
Outputs: raster=26, vector=22
Suite validation: OK
```

```text
Audited 40 test cases against 541 tool descriptions.
mean Jaccard   : 0.137
max Jaccard    : 0.286
above threshold: 0
POTENTIAL_LEAK : 0
```
