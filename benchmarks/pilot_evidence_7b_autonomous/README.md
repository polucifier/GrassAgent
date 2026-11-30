# Gate 3 autonomous pilot — qwen2.5-coder:7b (2026-11-30, lincalc-04)

Per-case artifacts of the 10-case semantic pilot
(`benchmarks/benchmark_prompts_pilot10.json`) in `--pipeline autonomous`
with `qwen2.5-coder:7b`. Companion to
`benchmarks/pilot_evidence_7b_manual_kb/` (same model and host).

## Provenance

| Item | Value |
|---|---|
| Host | `lincalc-04.fsv.cvut.cz` (`radchenko`), Debian 13, 36 cores, 188 GiB RAM |
| GPU | Tesla V100-PCIE-32GB (32 GiB) |
| Runtime | Docker image `grass-agent-tests:latest` (GRASS 8.5.0, Python 3.14) |
| Model | `qwen2.5-coder:7b` served by `ollama/ollama` with `--gpus all` |
| Embeddings | `nomic-embed-text` (knowledge-base RAG) |
| Context | `8192` (`OLLAMA_CONTEXT_LENGTH=8192`, manual budget 3686 tokens) |
| Dataset | `nc_basic_spm_grass7` at `/home/rhea/grassdata/nc_basic_spm_grass7` |
| Branch | `005-autonomous-react-pipeline`, commit `c7e6db2` |
| Date | 2026-11-30 |
| Wall clock | 3.8 min |

## Idle-GPU check

The Ollama container was restarted after the manual-kb run to unload the
model. `nvidia_smi_before.txt` then recorded **1 MiB used, 0% utilisation,
no running compute processes** immediately before this run.

## Command actually run

```bash
docker run --rm --network host --user 1009:1009 \
  -e HOME=/tmp \
  -e GRASS_OUTPUT_EXEC_DIR=benchmarks/pilot_evidence_7b_autonomous \
  -v /home/radchenko/grass-agent:/grass-agent \
  -v /home/radchenko/grassdata/nc_basic_spm_grass7:/home/rhea/grassdata/nc_basic_spm_grass7 \
  -w /grass-agent grass-agent-tests:latest \
  python -m benchmarks.run_gate3 \
    -s benchmarks/benchmark_prompts_pilot10.json \
    --dataset /home/rhea/grassdata/nc_basic_spm_grass7 \
    --model qwen2.5-coder:7b \
    --pipeline autonomous \
    --num-ctx 8192 \
    --max-tool-calls 6 \
    --clean \
    --report-path benchmarks/pilot_evidence_7b_autonomous/gate3_report.md
```

## Results

| Metric | Value |
|---|---|
| Cases completed | 10/10 |
| Pass@Executed | 8/10 = 80.0% |
| Pass@Semantic | 7/10 = 70.0% |
| Pass@1 | 3/10 = 30.0% |
| Pass@Healed | 8/10 = 80.0% |
| Static tier | 10 used of 20 |
| Runtime tier | 0 used of 20 |
| ReAct turns / tool calls | 21 / 21 |
| Manual cards rendered | 3 |
| Duplicate tool calls | 3 |
| Context overflow events | 0 |
| `PERMANENT` changed | no |
| Leaked scratch mapsets | none |

Failing cases: `pilot_tc_05` (unhealed static failures), `pilot_tc_32`
(unhealed schema misuse) and `pilot_tc_33` (semantic failure after a
static repair).

`pilot_tc_32` did not pivot successfully: all three attempts failed static
validation. One `attempt_1.trace.json` is retained for each of the ten cases,
along with the per-attempt scripts and outputs.

## Comparison with 7B manual-kb

| Pipeline | Pass@Executed | Pass@Semantic | `pilot_tc_32` |
|---|---:|---:|---|
| `manual-kb` | 9/10 (90.0%) | 8/10 (80.0%) | ❌ |
| `autonomous` (this run) | 8/10 (80.0%) | 7/10 (70.0%) | ❌ |

For 7B, autonomous mode was one case lower than manual-kb on both executed
and semantic passes. The 7B model did make ReAct tool calls (21 in total)
but still failed to resolve `pilot_tc_32`.

## Contents

- `gate3_report.md` — report written by the harness.
- `run.log` — full console transcript.
- `nvidia_smi_before.txt` — recorded idle-GPU check.
- `run_summary.json` and one directory per case with `case_result.json`,
  `final.py`, per-attempt scripts/stdout/stderr/logs, and
  `attempt_N.trace.json`.

Integrity: `gate3_report.md` sha256
`50664564c6bf4e6e238b506a37232bdc86928463edefbcfcc65b2ae65990fc69`.
