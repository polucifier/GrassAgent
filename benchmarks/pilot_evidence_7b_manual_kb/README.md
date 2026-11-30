# Gate 3 manual-kb pilot — qwen2.5-coder:7b (2026-11-30, lincalc-04)

Per-case artifacts of the 10-case semantic pilot
(`benchmarks/benchmark_prompts_pilot10.json`) in `--pipeline manual-kb`
with `qwen2.5-coder:7b`. Companion to
`benchmarks/pilot_evidence_7b_autonomous/` (same model and host).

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
| Wall clock | 4.8 min |

## Idle-GPU check

`nvidia_smi_before.txt` was captured immediately before the run:
**1 MiB used, 0% utilisation, no running compute processes**.

## Command actually run

```bash
docker run --rm --network host --user 1009:1009 \
  -e HOME=/tmp \
  -e GRASS_OUTPUT_EXEC_DIR=benchmarks/pilot_evidence_7b_manual_kb \
  -v /home/radchenko/grass-agent:/grass-agent \
  -v /home/radchenko/grassdata/nc_basic_spm_grass7:/home/rhea/grassdata/nc_basic_spm_grass7 \
  -w /grass-agent grass-agent-tests:latest \
  python -m benchmarks.run_gate3 \
    -s benchmarks/benchmark_prompts_pilot10.json \
    --dataset /home/rhea/grassdata/nc_basic_spm_grass7 \
    --model qwen2.5-coder:7b \
    --pipeline manual-kb \
    --num-ctx 8192 \
    --max-tool-calls 6 \
    --clean \
    --report-path benchmarks/pilot_evidence_7b_manual_kb/gate3_report.md
```

`--validate-pilot` passed before both 7B runs (10 cases, GRASS 8.5.0,
expectations sha256 `550a956c298ab9c76a36ce62dfd439ace0fef8feab6a0a4ad449b9f5f76403c4`,
PERMANENT sha256 `7ee9b49d11264d9497dd28358260dd5a7dccf719f2dbbc9a6c4d2b7fcd56630e`).

## Results

| Metric | Value |
|---|---|
| Cases completed | 10/10 |
| Pass@Executed | 9/10 = 90.0% |
| Pass@Semantic | 8/10 = 80.0% |
| Pass@1 | 8/10 = 80.0% |
| Pass@Healed | 9/10 = 90.0% |
| Static tier | 1 used of 20 |
| Runtime tier | 2 used of 20 |
| Manual cards rendered | 10 |
| Duplicate tool calls | 0 |
| Context overflow events | 0 |
| `PERMANENT` changed | no |
| Leaked scratch mapsets | none |

Failing cases: `pilot_tc_14` (semantic) and `pilot_tc_32` (unhealed
general exception).

## Comparison with 7B autonomous

| Pipeline | Pass@Executed | Pass@Semantic | `pilot_tc_32` |
|---|---:|---:|---|
| `manual-kb` (this run) | 9/10 (90.0%) | 8/10 (80.0%) | ❌ |
| `autonomous` | 8/10 (80.0%) | 7/10 (70.0%) | ❌ |

For 7B, autonomous mode was one case lower than manual-kb on both executed
and semantic passes, and neither mode resolved `pilot_tc_32`. Sampling is
unseeded, so a one-case difference is within noise; the `pilot_tc_32`
failure is consistent.

## Contents

- `gate3_report.md` — report written by the harness.
- `run.log` — full console transcript.
- `nvidia_smi_before.txt` — recorded idle-GPU check.
- `run_summary.json` and one directory per case with `case_result.json`,
  `final.py`, and per-attempt scripts/stdout/stderr/logs. `manual-kb` does
  not run ReAct, so there are no `attempt_N.trace.json` files.

Integrity: `gate3_report.md` sha256
`e43bfcb07846a5c0b5e31838389708882c435f9919c0339cd062f20a3ca7ac49`.
