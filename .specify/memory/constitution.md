# GrassAgent Constitution
<!-- Sync Impact Report
Version change: 1.5.0 → 1.6.0
Modified principles: IV (Phased Development Gates — clean four-mode pipeline surface,
pure zero-documentation baseline, 40-case semantic benchmark, WIND region audit)
Added sections: N/A
Removed sections: N/A
Amendment rationale: The evaluation surface now exposes exactly four active modes:
`no-rag` (pure zero-documentation baseline), `manual-kb` (default), `planned`, and
`autonomous`. The historical `legacy` mode is retired from the CLI and ablation
reporting but remains readable in saved artifacts. The semantic benchmark expands to
40 output-producing cases, and every executed candidate records a SHA-256 audit of
the scratch mapset WIND file so permanent computational-region mutation is visible
evidence rather than an unstated assumption. The strictly offline mandate, zero-chat
contract, `grass.tools` API requirement, two-tier repair budgets, duplicate rejection,
and report-only semantic oracle are unchanged.
Affected components: spec 005 and the evaluation harness; grass_agent config, results,
reporting, preflight, healing, manual_context, executor, and inner_wrapper modules;
code_generator; the Gate 2/3 harness entry points; tests and benchmark fixtures.
Migration plan: existing historical `case_result.json` and `run_summary.json` artifacts
continue to load with defaulted WIND fields. Active runs default to `manual-kb`; use
`--pipeline no-rag` for the zero-documentation baseline.
Follow-up TODOs: none.
-->

## Core Principles

### I. Core Mission & Scope
GrassAgent is an open-source, fully offline local AI agent that translates natural language geospatial instructions directly into executable GRASS Python scripts. The agent must operate completely autonomously without any network connectivity. The software shall always be referred to as GRASS (not GRASS GIS) in all generated scripts, documentation, and communications.

### II. Technology Stack & API Standards
All generated scripts must strictly use the modern `grass.tools` interface (`from grass.tools import Tools`). Legacy `grass.script.run_command` or raw CLI calls are strictly prohibited. All inference and embeddings must run strictly offline via Ollama. No external cloud APIs are permitted. The approved model stack is:
- LLM Code Generation: `qwen2.5-coder:7b` (baseline evaluation), `qwen2.5-coder:14b` and `qwen2.5-coder:32b` (extended benchmark comparison), and `qwen2.5-coder:3b` (rapid smoke testing)
- Embeddings & Retrieval: `nomic-embed-text:latest` for semantic search, RAG, and tool discovery

### III. Zero-Chat & Pure Script Contract
The agent is a code generator, not a chatbot. Model output must be strictly executable Python code only. All conversational pleasantries, explanations, summaries, and Markdown conversational wrappers are prohibited. The output must contain only valid Python syntax needed to execute the requested task.

### IV. Phased Development Gates
Development proceeds through strictly ordered, verifiable milestones:
- **Gate 1 (Completed):** Pure script contract adherence, static AST validity, and schema verification against `grass_knowledge.db`. Established baseline: 90.0% zero-shot static verification across the 40-case two-tier benchmark suite.
- **Gate 2 (Completed — Runtime Execution & Self-Healing):** Dynamic execution and closed-loop error correction.
  1. *Pre-flight Static Guard:* Generated scripts must pass Gate 1 static AST/schema validation before execution.
  2. *Headless Runtime Execution:* Scripts execute headlessly against designated sample datasets (e.g., North Carolina sample location) inside isolated scratch mapsets. Execution **primarily** uses the GRASS CLI sandbox `grass --tmp-mapset <dataset> --exec python3 <script>`, which provides process-level isolation so that C-level crashes in GRASS or its geospatial dependencies cannot terminate the evaluation harness. `grass.script.setup.init()` is **retained as a fallback worker** for host environments where the CLI sandbox is unsupported. Because the CLI sandbox provides a writable *default mapset* rather than a true sandbox, Principle V's zero-mutation mandate additionally requires an explicit filesystem-level guard on the persistent mapset.
  3. *Runtime Traceback Interception:* Capture and classify runtime `stderr` (missing layers, schema exceptions, syntax slips).
  4. *Autonomous Self-Healing Loop:* Re-prompt the local LLM with the execution traceback, previous code, and targeted RAG documentation under a bounded retry budget to achieve runtime convergence.
- **Gate 3 (Completed — Semantic Validation & Stateful Healing):** Geospatial correctness of generated outputs.
  1. *Read-Only Semantic Oracle:* After a zero-exit execution, assert raster statistics and vector topology/columns inside the same ephemeral session, using independently derived expectations.
  2. *Dual Metrics:* Report `Pass@Executed` and `Pass@Semantic` with separate denominators; Gate 2 `Pass@Healed` remains a historical comparison only.
  3. *Stateful Healing Memory:* Repair prompts carry the ordered attempt history and reject byte- or AST-identical duplicates before execution.
  4. *Independent Repair Tiers:* Static and runtime repairs have separate, configurable budgets; semantic failures are report-only and never consume either tier.
  5. *Computational-Region Audit:* Every executed candidate's scratch-mapset `WIND` file is hashed immediately before and after execution. Any change is reported as a region mutation; generated code that must change extent or resolution wraps `g.region` in `grass.script.use_temp_region()`.
- **Feature 004 (Completed — Manual-Grounded Knowledge Base and Candidate-Constrained Planning):** Step A built a strictly offline local GRASS 8.5 manual knowledge base with budgeted manual cards, strict closed-enum validation in the new modes only, and verbatim repair diagnostics. Step B added an opt-in candidate-constrained JSON planning stage whose plan is advisory and whose final output remains executable Python using `grass.tools`. Internal planner JSON is permitted as an intermediate workflow step but must never appear in the final script.
- **Feature 005 (Current Focus — Autonomous ReAct Tool-Query Pipeline, Step C):** The opt-in `--pipeline autonomous` mode starts Attempt 1 with zero pre-injected manual cards and authorizes only four bounded, deterministic, read-only pre-synthesis tool calls: `search_modules`, `get_manual_card`, `describe_vector`, and `describe_raster`. These tools query the local offline schema-v2 knowledge base and inspect `<map>@PERMANENT` metadata inside ephemeral `--tmp-mapset` sessions; they never run arbitrary GRASS processing commands and never create, modify, or delete files in `PERMANENT`. All reasoning, tool observations, and JSON remain internal. The final output remains strictly executable Python using `grass.tools` with zero conversational chatter. Gate 3's two-tier retry ledger, SHA-256 byte/AST no-op rejection, report-only semantic oracle, and the 515-test regression baseline are unchanged; exhausted or stalled loops fall back cleanly to `manual-kb` synthesis without charging a repair tier.
- **Subsequent Milestones (Future Work):**
  1. *Hybrid Model Backends:* Optional cloud API adapter allowing users to toggle between local offline inference (Ollama) and cloud LLMs; this is future work beyond Feature 005, which remains fully offline.
  2. *Native GRASS UI Integration:* Native GRASS wxGUI extension and interactive session tooling.

### V. Code Quality & Pre-flight Execution Safety
Every generated script must be fully self-contained with explicit imports. All `grass.tools` invocations must use strongly typed keyword arguments. Positional arguments and hallucinated parameters are prohibited. Generated scripts must never be executed against persistent production mapsets; all runtime evaluations must occur in isolated, ephemeral test mapsets.

## Governance

This constitution supersedes all other development practices. Amendments require documented rationale, version increment per semantic versioning (MAJOR for backward-incompatible principle changes, MINOR for new principles or material expansions, PATCH for clarifications), and migration plan for affected components. All PRs and reviews must verify compliance with these principles. Complexity must be justified against the zero-chat contract and offline-first mandate.

**Version**: 1.6.0 | **Ratified**: 2026-09-22 | **Last Amended**: 2026-11-30
