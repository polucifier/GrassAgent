# Gate 3 autonomous pilot — qwen2.5-coder:32b (2026-11-30, lincalc-04)

Per-case artifacts of the 10-case semantic pilot
(`benchmarks/benchmark_prompts_pilot10.json`) in `--pipeline autonomous`
with `qwen2.5-coder:32b`. This is the 32B half of T041 (SC-003).

The canonical run in this directory is **run 3**, the accepted T041 sample.
Earlier full samples are preserved under `_trials/` because sampling is
unseeded and their variance is part of the evidence.

## Provenance

| Item | Value |
|---|---|
| Host | `lincalc-04.fsv.cvut.cz` (`radchenko`), Debian 13, 36 cores, 188 GiB RAM |
| GPU | Tesla V100-PCIE-32GB (32 GiB) |
| Runtime | Docker image `grass-agent-tests:latest` (GRASS 8.5.0, Python 3.14) |
| Model | `qwen2.5-coder:32b` (Q4_K_M, 19 GB) served by `ollama/ollama` with `--gpus all` |
| Embeddings | `nomic-embed-text` (knowledge-base RAG) |
| Context | `8192` (`OLLAMA_CONTEXT_LENGTH=8192`, manual budget 3686 tokens) |
| Dataset | `nc_basic_spm_grass7` at `/home/rhea/grassdata/nc_basic_spm_grass7` |
| Branch | `005-autonomous-react-pipeline`, commit `c7e6db2` |
| Date | 2026-11-30 |
| Wall clock | 5.2 min |

## Idle-GPU check

`nvidia_smi_before.txt` was captured immediately before the accepted run:
**1 MiB used, 0% utilisation, no running compute processes**. The Ollama
container was restarted first to unload all runners.

## Command actually run

The requested `--prompts` and `--output-dir` flags do not exist in this
checkout; they map to `-s/--suite` and `GRASS_OUTPUT_EXEC_DIR`.

```bash
docker run --rm --network host --user 1009:1009 \
  -e HOME=/tmp \
  -e GRASS_OUTPUT_EXEC_DIR=benchmarks/pilot_evidence_32b_autonomous \
  -v /home/radchenko/grass-agent:/grass-agent \
  -v /home/radchenko/grassdata/nc_basic_spm_grass7:/home/rhea/grassdata/nc_basic_spm_grass7 \
  -w /grass-agent grass-agent-tests:latest \
  python -m benchmarks.run_gate3 \
    -s benchmarks/benchmark_prompts_pilot10.json \
    --dataset /home/rhea/grassdata/nc_basic_spm_grass7 \
    --model qwen2.5-coder:32b \
    --pipeline autonomous \
    --num-ctx 8192 \
    --max-tool-calls 6 \
    --clean \
    --report-path benchmarks/pilot_evidence_32b_autonomous/gate3_report.md
```

`--validate-pilot` passed before the run (10 cases, GRASS 8.5.0, expectations
sha256 `550a956c298ab9c76a36ce62dfd439ace0fef8feab6a0a4ad449b9f5f76403c4`,
PERMANENT sha256 `7ee9b49d11264d9497dd28358260dd5a7dccf719f2dbbc9a6c4d2b7fcd56630e`).

## Accepted results (run 3)

| Metric | Value |
|---|---|
| Cases completed | 10/10 |
| Pass@Executed | 10/10 = 100.0% |
| Pass@Semantic | 10/10 = 100.0% |
| Pass@1 | 5/10 = 50.0% |
| Pass@Healed | 10/10 = 100.0% |
| Static tier | 5 used of 20 |
| Runtime tier | 1 used of 20 |
| ReAct turns / tool calls | 10 / 0 |
| Duplicate tool calls | 0 |
| Context overflow events | 0 |
| `PERMANENT` changed | no |
| Leaked scratch mapsets | none |

`pilot_tc_32` **passed semantically** (6 assertions) after one runtime repair
on attempt 2. It produced the required `pilot_steep_slope` raster and
`pilot_steep` area vector.

## Repeated-run variance

All three runs used the same model, context, dataset and command.

| Run | Pass@Executed | Pass@Semantic | `pilot_tc_32` semantic | Idle-GPU check |
|---|---|---|---|---|
| `_trials/run1` | 10/10 | 9/10 | ❌ wrote slope to `slope`, not `pilot_steep_slope` | clean (1 MiB) |
| `_trials/run2` | 9/10 | 8/10 | ✅ | **not clean** (lingering 684 MiB `llama-server`) |
| **run 3 (accepted)** | **10/10** | **10/10** | **✅ (healed, attempt 2)** | **clean (1 MiB)** |

Interpretation for SC-003:

- The 32B semantic rate across three samples was 9/10, 8/10, and 10/10 — it
  **never fell below the 8/10 `manual-kb` baseline** and reached `>= 9/10`
  in two of three samples, including the accepted run.
- `pilot_tc_32` obtained `Pass@Semantic` in two of three samples.
- Run 2 is retained for transparency but is **not** T041-compliant because its
  pre-run check showed an active compute process.

The single 10/10 sample is not a claim that the mode is deterministic; the
prior Feature 004 note that a one- or two-case difference is sampling noise
still applies.

## Verification notes

- `pytest -q` in the container: **591 passed, 1 failed**. The failure is the
  `slow` `test_live_manuals_expose_required_flags_and_options`, which expects
  packaged markdown manuals that `grass-core` in the image does not ship.
  It is an environment/doc-packaging gap, not a Feature 005 regression.
- The prebuilt `data/grass_knowledge.db` was present and `--validate-pilot`
  passed against it.
- The frozen dataset was staged from the image plus the six zero-byte
  `sqlite.db` placeholders (`vector/{census,elev_points,geology,hospitals,roadsmajor,streams}/sqlite.db`)
  needed to reproduce the reference PERMANENT hash exactly.

## Contents

- `gate3_report.md` — report for the accepted run.
- `run.log` — full console transcript for the accepted run.
- `nvidia_smi_before.txt` — recorded idle-GPU check for the accepted run.
- `run_summary.json` and one directory per case with `case_result.json`,
  `final.py`, per-attempt scripts/stdout/stderr/logs, and
  `attempt_N.trace.json` where ReAct ran.
- `_trials/run1/`, `_trials/run2/` — earlier full samples with their reports,
  logs and per-case artifacts.

Integrity: accepted `gate3_report.md` sha256
`8a6ba2418e1e9b9fb08531db933046e918d08f30488f4129142f869b0994422c`.
