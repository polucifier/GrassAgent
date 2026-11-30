# Gate 3 autonomous pilot — qwen2.5-coder:14b (2026-11-30, lincalc-04)

Per-case artifacts of the 10-case semantic pilot
(`benchmarks/benchmark_prompts_pilot10.json`) in `--pipeline autonomous`
with `qwen2.5-coder:14b`. This is the 14B half of T041 (SC-003).

## Provenance

| Item | Value |
|---|---|
| Host | `lincalc-04.fsv.cvut.cz` (`radchenko`), Debian 13, 36 cores, 188 GiB RAM |
| GPU | Tesla V100-PCIE-32GB (32 GiB) |
| Runtime | Docker image `grass-agent-tests:latest` (GRASS 8.5.0, Python 3.14) |
| Model | `qwen2.5-coder:14b` served by `ollama/ollama` with `--gpus all` |
| Embeddings | `nomic-embed-text` (knowledge-base RAG) |
| Context | `8192` (`OLLAMA_CONTEXT_LENGTH=8192`, manual budget 3686 tokens) |
| Dataset | `nc_basic_spm_grass7` at `/home/rhea/grassdata/nc_basic_spm_grass7` |
| Branch | `005-autonomous-react-pipeline`, commit `c7e6db2` |
| Date | 2026-11-30 |
| Wall clock | 4.5 min |

## Idle-GPU check

`nvidia_smi_before.txt` was captured immediately before the run: **1 MiB
used, 0% utilisation, no running compute processes**.

## Command actually run

The requested `--prompts` and `--output-dir` flags do not exist in this
checkout; they map to `-s/--suite` and `GRASS_OUTPUT_EXEC_DIR`.

```bash
docker run --rm --network host --user 1009:1009 \
  -e HOME=/tmp \
  -e GRASS_OUTPUT_EXEC_DIR=benchmarks/pilot_evidence_14b_autonomous \
  -v /home/radchenko/grass-agent:/grass-agent \
  -v /home/radchenko/grassdata/nc_basic_spm_grass7:/home/rhea/grassdata/nc_basic_spm_grass7 \
  -w /grass-agent grass-agent-tests:latest \
  python -m benchmarks.run_gate3 \
    -s benchmarks/benchmark_prompts_pilot10.json \
    --dataset /home/rhea/grassdata/nc_basic_spm_grass7 \
    --model qwen2.5-coder:14b \
    --pipeline autonomous \
    --num-ctx 8192 \
    --max-tool-calls 6 \
    --clean \
    --report-path benchmarks/pilot_evidence_14b_autonomous/gate3_report.md
```

`--validate-pilot` passed before the run (10 cases, GRASS 8.5.0, expectations
sha256 `550a956c298ab9c76a36ce62dfd439ace0fef8feab6a0a4ad449b9f5f76403c4`,
PERMANENT sha256 `7ee9b49d11264d9497dd28358260dd5a7dccf719f2dbbc9a6c4d2b7fcd56630e`).

## Results

| Metric | Value |
|---|---|
| Cases completed | 10/10 |
| Pass@Executed | 7/10 = 70.0% |
| Pass@Semantic | 6/10 = 60.0% |
| Pass@1 | 2/10 = 20.0% |
| Pass@Healed | 7/10 = 70.0% |
| Static tier | 11 used of 20 |
| Runtime tier | 2 used of 20 |
| ReAct turns / tool calls | 14 / 7 |
| Duplicate tool calls | 1 |
| Context overflow events | 0 |
| `PERMANENT` changed | no |
| Leaked scratch mapsets | none |

Failing cases: `pilot_tc_05` (semantic), `pilot_tc_06` (unhealed),
`pilot_tc_32` (unhealed) and `pilot_tc_33` (unhealed).

## Interpretation

At 14B, autonomous mode scored **6/10 semantic — below the 8/10 `manual-kb`
14B baseline** recorded in `benchmarks/feature004_ablation_14b.md`. In
particular `pilot_tc_32` was not resolved by this sample. SC-003's
`>= 9/10` and `>= 8/10` acceptance thresholds apply to the strongest
configuration (32B); see `benchmarks/pilot_evidence_32b_autonomous/`.
Single 14B samples are also unseeded, so this one run should not be read as a
stable mode-level estimate.

## Contents

- `gate3_report.md` — report written by the harness.
- `run.log` — full console transcript.
- `nvidia_smi_before.txt` — recorded idle-GPU check.
- `run_summary.json` and one directory per case with `case_result.json`,
  `final.py`, per-attempt scripts/stdout/stderr/logs, and
  `attempt_N.trace.json` where ReAct ran.

Integrity: `gate3_report.md` sha256
`1102e657d3afcb73c216df18f31f8d77f975b994490069739cc1e3cd12ba85e6`.
