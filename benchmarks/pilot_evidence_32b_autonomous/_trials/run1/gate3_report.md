# Gate 3 Report — Semantic Validation & Stateful Healing

- **Model**: `qwen2.5-coder:32b`
- **Pipeline**: `autonomous`
- **Context**: `8192` (manual budget `3686` tokens)
- **GRASS**: `8.5.0`
- **Dataset**: `nc_basic_spm_grass7`
- **Suites**: benchmark_prompts_pilot10.json
- **Cases**: 10 completed of 10
- **Static tier**: limit (sum) 20, used 3, remaining 17
- **Runtime tier**: limit (sum) 20, used 2, remaining 18
- **Pilot expectations**: `550a956c298ab9c76a36ce62dfd439ace0fef8feab6a0a4ad449b9f5f76403c4` (reviewed)
- **Resume**: no

## Gate 3 metrics

| Suite | Cases | Pass@Executed | Pass@Semantic | Semantic cases |
|---|---|---|---|---|
| `benchmark_prompts_pilot10.json` | 10 | 10/10 = 100.0% | 9/10 = 90.0% | 10 |
| **Overall** | 10 | 10/10 = 100.0% | 9/10 = 90.0% | 10 |

Execution→semantic gap over the semantic subset: 10/10 = 100.0% − 9/10 = 90.0% = **10.0 pp**.

## Pipeline diagnostics

| Metric | Value |
|---|---|
| Pipeline | `autonomous` |
| Context / manual budget | 8192 / 3686 tokens |
| Manual cards rendered | 1 |
| Manual budget failures | 0 |
| Context overflow events | 0 |
| Plan attempts | 0 |
| Plan repairs | 0 |
| Plan fallbacks | 0 |
| Replans | 0 |
| Shortlist shortfalls | 0 |
| ReAct turns | 11 |
| Tool calls | 2 |
| Duplicate tool calls | 0 |
| Layer inspections | 1 |
| Autonomous fallbacks | 0 |
| Tool swaps | 0 |

## Semantic failures

| Case | Output | Check | Expected | Observed | Tolerance | Verdict |
|---|---|---|---|---|---|---|
| pilot_tc_32 | pilot_steep_slope | non_null_count | 1 | — | — | ❌ |
| pilot_tc_32 | pilot_steep_slope | value_range | [0, 90] | — | — | ❌ |
| pilot_tc_32 | pilot_steep_slope | mean | 3.86452 | — | 1% | ❌ |

| Check | Failures |
|---|---|
| mean | 1 |
| value_range | 1 |
| geometry_type | 0 |
| required_columns | 0 |
| feature_count | 0 |
| non_null_count | 1 |

## Repair budget usage

| Tier | Limit (sum) | Used | Remaining | Cases exhausting tier |
|---|---|---|---|---|
| static | 20 | 3 | 17 | 0 |
| runtime | 20 | 2 | 18 | 1 |

## No-op duplicate detection

| Metric | Value |
|---|---|
| Duplicate candidates detected | 0 |
| Rejected before execution | 0 |
| Accepted duplicates executed | 0 |
| Cases resolved by parameter pivot | 1 |
| No-op attempts recorded | 0 |

## Per-case results

| Case | Tier | Category | Pass@Executed | Pass@Semantic | Attempts | Static used | Runtime used | Duplicates |
|---|---|---|---|---|---|---|---|---|
| `pilot_tc_01` | 1 | single_tool | ✅ | ✅ | 1 | 0 | 0 | 0 |
| `pilot_tc_05` | 1 | multi_step | ✅ | ✅ | 1 | 0 | 0 | 0 |
| `pilot_tc_06` | 1 | multi_step | ✅ | ✅ | 2 | 1 | 0 | 0 |
| `pilot_tc_08` | 1 | edge_case | ✅ | ✅ | 1 | 0 | 0 | 0 |
| `pilot_tc_09` | 1 | edge_case | ✅ | ✅ | 1 | 0 | 0 | 0 |
| `pilot_tc_12` | 2 | single_tool | ✅ | ✅ | 1 | 0 | 0 | 0 |
| `pilot_tc_14` | 2 | single_tool | ✅ | ✅ | 4 | 1 | 2 | 0 |
| `pilot_tc_18` | 2 | single_tool | ✅ | ✅ | 1 | 0 | 0 | 0 |
| `pilot_tc_32` | 2 | multi_step | ✅ | ❌ | 1 | 0 | 0 | 0 |
| `pilot_tc_33` | 2 | multi_step | ✅ | ✅ | 2 | 1 | 0 | 0 |

## Interpretation caveats

- **Semantic pass is not universal correctness.** It means the declared assertions passed, not that the geospatial result is globally correct.
- **Exit status is not correctness.** A script that runs cleanly may still produce the wrong map; Gate 3 separates the two verdicts for that reason.
- **Generation is stochastic.** A one- or two-case difference is within sampling noise and should not be reported as a reliable improvement.
- **Semantic assertions never trigger repair.** A semantic failure is measured and reported; it generates no repair prompt and consumes no tier.
- **Pilot expectations are independent.** Expected values come from human-reviewed reference scripts, never from candidate output.

## Gate 2 historical comparison

| Metric | Value |
|---|---|
| Gate 1 static validity (constitution IV) | 90.0% |
| Gate 2 Pass@1 | 11/40 = 27.5% |
| Gate 2 Pass@Healed | 13/40 = 32.5% |
| Healing gain (absolute) | +5.0 pp |
| Healing gain (relative) | +18.2% |

Gate 1 and Gate 2 are measured by **different harnesses**: Gate 1 asks whether a script parses and matches a schema, Gate 2 whether it executes; Gate 3 asks whether the produced maps satisfy declared assertions. `Pass@Healed` is a Gate 2 executability figure and is not on the same scale as Gate 3 semantics.

## Integrity evidence

| Check | Result |
|---|---|
| Persistent mapset unchanged | ✅ yes |
| Leaked scratch directories | 0  |
| Accepted duplicate executions | 0 ✅ |
| Non-evaluated cases excluded from semantic rate | ✅ yes (none) |
| Report regenerated without model/GRASS | ✅ yes (persisted results only) |

- `permanent_hash_before`: `7ee9b49d11264d9497dd28358260dd5a7dccf719f2dbbc9a6c4d2b7fcd56630e`
- `permanent_hash_after`: `7ee9b49d11264d9497dd28358260dd5a7dccf719f2dbbc9a6c4d2b7fcd56630e`
- `pilot_suite_hash`: `8cbcac67a45be0952900c8d614f76c007e5cd1b13bc92fc54ea6ae8d09182e37`
- `pilot_expectations_hash`: `550a956c298ab9c76a36ce62dfd439ace0fef8feab6a0a4ad449b9f5f76403c4`

