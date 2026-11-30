# Causora Research Review & Prior-Work Comparison

## 1. Purpose and Research Integrity Policy

Before implementing Causora, we surveyed existing open-source Root Cause Analysis (RCA) benchmarks, agentic frameworks, and recent LLM reliability studies.

**Positioning Statement:**  
Causora must **not** claim to be the first evidence-grounded RCA system, the first LLM RCA benchmark, or the first work on LLM abstention. Its contribution is scoped accurately as a **lightweight, deterministic-first, reproducible local implementation and evaluation harness for controlled evidence perturbations, citation/consistency verification, and abstention in AI-assisted RCA**.

All repository code licenses and dataset reuse terms must be inspected separately before incorporating any external code or data. Causora implements its own synthetic dataset and architecture from scratch rather than copying upstream repositories.

---

## 2. Prior Work Comparison

### 2.1 OpenRCA
- **Name & Year:** *OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?* (`microsoft/OpenRCA`), **2025** (ICLR 2025).
- **Objective:** Benchmark LLMs and LLM agents on diagnosing real-world style software failures from large-scale, heterogeneous cloud telemetry.
- **Methodology:** Evaluates LLMs and **RCA-agent**, an execution-based baseline that writes/runs Python data-retrieval scripts over telemetry CSVs rather than stuffing raw telemetry into the prompt context window. OpenRCA 2.0 extensions add step-wise causal propagation evaluation (e.g., PAVE).
- **Dataset & Format:** ~335 failure cases in the initial release across three enterprise systems (**Telecom**, **Bank**, **Market**) with **>68 GB** of telemetry organized by `{SYSTEM}/{query.csv, record.csv, telemetry/{YYYY_MM_DD}/{log, metric, trace}/*.csv}`. Metric CSVs include component identifier (`cmdb_id`), KPI name, timestamp, and value.
- **Evaluation Metrics:** Exact root-cause identification accuracy (component and reason matching against `record.csv`); OpenRCA 2.0 extensions add step-wise causal graph metrics such as Edge F1.
- **Handling of Missing / Contradictory Evidence:** OpenRCA is designed around evaluating accuracy on fixed real-style telemetry dumps (where noisy/missing signals or competing anomalies occur naturally across microservices) rather than running controlled per-incident ablation/contradiction/insufficiency perturbations or abstention scoring.
- **Limitations:**
  - Heavy resource footprint (~32 GB RAM and ~80 GB local storage recommended), making it impractical for lightweight 20 GB-free laptop experiments.
  - Low baseline exact accuracy (~11.3% with Claude 3.5 + RCA-agent in initial evaluations) without explicit evidence-sufficiency abstention.
- **Relevance to Causora:** Motivates strict separation between LLM-visible query/telemetry inputs and evaluator-only `record.csv` ground truth, programmatic evidence filtering before LLM calls, and verifying causal support beyond final labels.
- **Code vs. Dataset License Rules:** Repository code is under the **MIT License**; dataset-specific terms and attribution notices in `microsoft/OpenRCA` must be checked separately before any redistribution.

---

### 2.2 RCAEval
- **Name & Year:** *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems* (`phamquiluan/RCAEval`), **2024–2025** (WWW / ASE / FSE associated publications).
- **Objective:** Provide a unified benchmark suite and evaluation harness for comparing classical, statistical, and multi-modal RCA algorithms on microservice failures.
- **Methodology:** Evaluates statistical and ML fault-localization baselines (e.g., BARO and integrated RCA baselines) across standardized microservice fault-injection packages.
- **Dataset & Format:** **735 real failure cases** across 9 datasets on 3 microservice applications (**Online Boutique**, **Sock Shop**, **Train Ticket**), split into **RE1** (375 metric-only cases: CPU, MEM, DISK, DELAY, LOSS), **RE2** (270 multi-modal cases adding SOCKET), and **RE3** (90 code-level F1–F5 cases). Each case contains `metrics.json`/`metrics.csv`, `logs.csv`, `traces.csv`, and `inject_time.txt`.
- **Evaluation Metrics:** **Top-$K$ Accuracy (Hit Rate @ $K$)** for $K = 1, 3, 5$, **Average Rank (AR)**, and **Mean Reciprocal Rank (MRR)**.
- **Handling of Missing / Contradictory Evidence:** Evaluates ranking accuracy over fixed benchmark fault runs (some cases naturally contain flat/uninformative metrics or competing downstream symptoms), but does not include controlled evidence deletion, misleading/contradictory injection tests, citation auditing, or explicit abstention.
- **Limitations:** Focused on ranking suspect microservice components/metrics rather than evaluating LLM causal explanations, evidence ID grounding, or abstention behavior.
- **Relevance to Causora:** Informs Causora's fault categories (CPU, memory, disk, network delay/loss, dependency/socket faults), pre/post-fault timeline framing (`inject_time`), and optional Phase 8+ secondary validation if disk budget permits a tiny subset.
- **Code vs. Dataset License Rules:** Core framework code is under the **MIT License**; Zenodo/Figshare datasets are published under **CC BY 4.0** (attribution required); integrated third-party baselines retain individual licenses (MIT, Apache-2.0, BSD) listed in the repository's `LICENSES` directory.

---

### 2.3 GALA (GALA+)
- **Name & Year:** *GALA: Graph-Augmented LLM Agents for Root Cause Analysis and Incident Response in Microservices* (`EvanTian233/GALA-for-RCA`), **2026** (ASE '26).
- **Objective:** Reduce LLM hallucinations and bridge fault localization to actionable incident response in microservice architectures.
- **Methodology:** Four-phase graph-guided multi-agent workflow: (1) BARO + **STRIX** topology/trace ranking fused with Reciprocal Rank Fusion, (2) pod-centric diagnostic bundles (per-second metrics, filtered exception logs, 1-hop dependency subgraphs), (3) depth-bounded parallel graph-guided agent search, and (4) remediation synthesis.
- **Dataset & Format:** Multi-modal microservice observability data (metrics, exception logs, distributed traces, and service dependency topology graphs).
- **Evaluation Metrics:** **AC@1** (Top-1 localization accuracy) and **SURE-Score** (an SRE-guided rubric assessing practical and structural quality of RCA outputs rather than surface text metrics like BLEU/ROUGE).
- **Handling of Missing / Contradictory Evidence:** Mitigates noisy/competing downstream signals by bounding agent search along the service dependency graph and compacting telemetry into high-signal bundles, rather than running explicit citation verification or forced abstention on stripped/contradictory evidence.
- **Limitations:** Multi-agent orchestration requires multiple LLM passes and rich distributed trace topologies that are unavailable in single-node or incomplete-telemetry incidents.
- **Relevance to Causora:** Shows the value of structured evidence compaction and rubric-based structural evaluation instead of BLEU/ROUGE or uncalibrated confidence scores.
- **Code vs. Dataset License Rules:** Paper/artifacts reference **CC BY 4.0**; inspect the GitHub repository's license file directly before reusing any code or artifacts.

---

### 2.4 OpsLens
- **Name & Year:** *OpsLens: Runbook-Free Root Cause Analysis via Multi-agent Collaboration and Tool Management* (`huanghy95/OpsLens`), **2026** (ASE 2026).
- **Objective:** Perform multi-modal RCA without relying on prebuilt static runbooks or fixed diagnostic playbooks.
- **Methodology:** Multi-agent LLM collaboration using two-stage dynamic tool generation and quality-focused tool management over logs, metrics, and traces.
- **Dataset & Format:** Multi-modal observability datasets including **OpenRCA** (`coding/dataset/{System}/telemetry/{Date}/{log, metric, trace}`).
- **Evaluation Metrics:** Localization precision / Top-$K$ accuracy and tool-use/iteration efficiency across multi-agent diagnostic loops.
- **Handling of Missing / Contradictory Evidence:** Relies on multi-agent reasoning and dynamically generated analysis tools to recover context from telemetry; remains vulnerable to missing/unsynchronized observability data and LLM reasoning errors, with no deterministic abstention or citation-audit gate.
- **Limitations:** High inference latency and cold-start overhead from multi-agent loops and dynamic tool synthesis (unsuitable for small local 3B models on 6 GB VRAM), plus sensitivity to telemetry completeness.
- **Relevance to Causora:** Directly motivates Causora's constraint against multi-agent orchestration and dynamic code-generation loops in v1 in favor of simple, deterministic Python verification.
- **Code vs. Dataset License Rules:** Repository root `LICENSE` file in `huanghy95/OpsLens` has not been directly inspected yet; verify code license separately from external OpenRCA dataset terms before any reuse. (Causora copies no OpsLens code.)

---

### 2.5 SerOps
- **Name & Year:** *SerOps* (`getserops/serops`), **2024–2026** (Active open-source project).
- **Objective:** Provide a self-hosted, production-oriented AI RCA tool that correlates observability signals and recent code changes to explain incidents and reduce alert noise.
- **Methodology:** Periodically scans logs, infrastructure metrics, traces, deployment events, and git commits/diffs to group noisy alerts and produce natural-language timelines pointing to probable offending commits/authors.
- **Dataset & Format:** Live production telemetry streams, deploy metadata, and git commit diffs rather than a static labeled academic benchmark.
- **Evaluation Metrics:** Operational alert clustering and incident explanation workflows (not a formal quantitative perturbation/abstention benchmark).
- **Handling of Missing / Contradictory Evidence:** Focuses on cross-signal correlation and alert deduplication for engineering triage; does not implement counterfactual evidence perturbation tests, deterministic citation verification, or formal abstention benchmarks.
- **Limitations:** Production monitoring/correlation stack outside Causora's scope discipline; no controlled ground-truth perturbation harness.
- **Relevance to Causora:** Illustrates why deployment/configuration changes alongside logs and metrics are crucial timeline signals for realistic incidents.
- **Code vs. Dataset License Rules:** **GNU AGPL-3.0** (with separate paid commercial licensing). Because AGPL-3.0 is strong network copyleft and Causora uses the **MIT License**, Causora will not reuse SerOps code.

---

### 2.6 LLM Abstention, Evidence Sufficiency, and Perturbation Findings (2024–2025)
Recent studies on LLM troubleshooting, RAG evidence sufficiency, and AIOps reasoning failures establish three core findings:
1. **High Over-Answering on Insufficient/Conflicting Evidence:** Benchmarks testing missing or conflicting evidence report frontier LLMs over-answering roughly **65%–91%** of the time instead of abstaining.
2. **Telemetry Perturbation Sensitivity:** When noisy, misaligned, or incomplete telemetry slices are introduced, models exhibit fabricated evidence references and evidential-insufficiency attribution errors.
3. **Architecture Beats Scale for Abstention:** Increasing parameter count alone does not solve abstention; explicit deterministic verification harnesses and abstention gates are necessary.

---

## 3. Summary Gap Matrix

| System / Benchmark | Local 3B-Friendly | Deterministic Citation & Timeline Verifier | Controlled Evidence Perturbations (5 Modes) | Explicit Abstention & Selective Accuracy |
| --- | --- | --- | --- | --- |
| **OpenRCA** | No | Partial (OpenRCA 2.0 causal paths) | No | No |
| **RCAEval** | Yes (classical metrics) | N/A (ranking outputs) | No | No |
| **GALA / GALA+** | No | Graph bounding, not claim audit | No | No |
| **OpsLens** | No | No | No | No |
| **SerOps** | Partial | No | No | No |
| **Causora (Target)** | **Yes** (`qwen2.5:3b` / `llama3.2:3b`) | **Yes** | **Yes** | **Yes** |

---

## 4. Phase 1 Research Checklist

- [x] Literature metadata, datasets, metrics, missing/contradictory handling, and limitations recorded for `OpenRCA`, `RCAEval`, `GALA`, `OpsLens`, and `SerOps`.
- [x] Code licenses vs. dataset licenses distinguished (`MIT`, `CC BY 4.0`, `AGPL-3.0`; `OpsLens` repo `LICENSE` flagged for manual verification prior to any code reuse).
- [x] Honest novelty framing documented (lightweight, reproducible implementation of controlled evidence perturbations and deterministic verification for AI-based RCA).
- [ ] Optional (Phase 8+): Evaluate a small `CC BY 4.0` `RCAEval` subset only after the synthetic pipeline and experiments are complete and verified within the `20.49 GB` disk budget.
