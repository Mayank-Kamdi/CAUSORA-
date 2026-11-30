# Causora Research Review & Prior-Work Comparison

## 1. Purpose and Research Integrity Policy

Before implementing Causora, we surveyed existing open-source Root Cause Analysis (RCA) benchmarks, agentic frameworks, and recent LLM reliability studies.

**Positioning Statement:**  
Causora must **not** claim to be the first evidence-grounded RCA system, the first LLM RCA benchmark, or the first work on LLM abstention. Its contribution is scoped accurately as a **lightweight, deterministic-first, reproducible local implementation and evaluation harness for controlled evidence perturbations, citation/consistency verification, and abstention in AI-assisted RCA**.

All repository licenses and dataset reuse terms must be inspected directly before incorporating any external code or data. Causora implements its own synthetic dataset and architecture from scratch rather than copying upstream repositories.

---

## 2. Prior Work Comparison

### 2.1 OpenRCA
- **Paper / Project:** *OpenRCA: Can Large Language Models Locate the Root Cause of Software Failures?* (`microsoft/OpenRCA`)
- **Publication Year:** 2025 (ICLR 2025)
- **Research Objective:** Benchmark LLMs and LLM agents on diagnosing real-world style software failures from large-scale, heterogeneous cloud telemetry.
- **Methodology:** Provides a standardized benchmark and **RCA-agent**, an execution-based baseline that writes/runs Python data-retrieval scripts over telemetry CSVs rather than stuffing raw logs directly into an LLM context window. Later extensions (e.g., OpenRCA 2.0) add step-wise causal propagation evaluation (such as PAVE).
- **Dataset:** ~335 failure cases in the initial release across three enterprise systems (**Telecom**, **Bank**, **Market**) accompanied by **>68 GB** of multi-modal telemetry (`metric`, `trace`, `log` CSVs plus `query.csv` and `record.csv` ground truth).
- **Evaluation Metrics:** Exact root-cause identification accuracy (component/reason matching against `record.csv`); newer extensions include step-wise causal graph metrics such as Edge F1.
- **Limitations:**
  - Heavy resource footprint (~32 GB RAM and ~80 GB storage recommended locally), making it impractical for lightweight 20 GB-free laptop experimentation.
  - Even strong frontier models scored modestly (~11.3% with Claude 3.5 + RCA-agent in initial evaluations), highlighting reasoning gaps on messy telemetry.
  - Focuses primarily on outcome localization accuracy over fixed dumps rather than controlled single-incident counterfactual perturbations (missing/misleading/contradictory/insufficient slices).
- **Relevance to Causora:** Demonstrates the value of separating raw telemetry from evaluator ground truth (`record.csv`), structured programmatic filtering before LLM calls, and evaluating intermediate causal support rather than final answers alone.
- **License & Reuse Conditions:** Code repository under **MIT License**; inspect dataset-specific notices before redistributing any subset.

---

### 2.2 RCAEval
- **Paper / Project:** *RCAEval: A Benchmark for Root Cause Analysis of Microservice Systems* (`phamquiluan/RCAEval`)
- **Publication Year:** 2024–2025 (WWW / ASE / FSE associated publications)
- **Research Objective:** Provide a unified benchmark suite and evaluation harness for comparing classical, statistical, and multi-modal RCA algorithms on microservice failures.
- **Methodology:** Evaluates fault localization baselines (e.g., BARO and integrated statistical/ML RCA baselines) across standardized microservice failure packages containing `metrics.json`/`metrics.csv`, `logs.csv`, `traces.csv`, and `inject_time.txt`.
- **Dataset:** **735 real failure cases** across 9 datasets on 3 microservice applications (**Online Boutique**, **Sock Shop**, **Train Ticket**), split into:
  - **RE1 (375 cases):** Metric-only (CPU, MEM, DISK, DELAY, LOSS).
  - **RE2 (270 cases):** Multi-modal (metrics, logs, traces; adds SOCKET).
  - **RE3 (90 cases):** Multi-source telemetry for code-level faults (F1–F5).
- **Evaluation Metrics:** Ranking metrics: **Top-$K$ Accuracy / Hit Rate @ $K$** ($K = 1, 3, 5$), **Average Rank (AR)**, and **Mean Reciprocal Rank (MRR)**.
- **Limitations:**
  - Designed primarily to rank suspect services/metrics on fixed microservice fault-injection runs.
  - Does not test whether an LLM explanation cites valid evidence IDs, avoids unsupported causal claims, resolves explicit contradictions, or abstains when decisive evidence is removed.
- **Relevance to Causora:** Provides clear fault taxonomy inspiration (CPU, memory, disk, network delay/loss, socket/dependency issues), pre/post-fault timestamp framing (`inject_time`), and clean dataset modularity. Potential Phase 8+ secondary validation source if disk space permits downloading a tiny subset.
- **License & Reuse Conditions:** Framework code under **MIT License**; Zenodo/Figshare datasets under **CC BY 4.0** (attribution required); integrated third-party baseline wrappers carry individual licenses listed in the repo's `LICENSES` directory.

---

### 2.3 GALA (GALA+)
- **Paper / Project:** *GALA: Graph-Augmented LLM Agents for Root Cause Analysis and Incident Response in Microservices* (`EvanTian233/GALA-for-RCA`)
- **Publication Year:** 2026 (ASE '26)
- **Research Objective:** Reduce LLM hallucinations and bridge fault localization to actionable incident response in microservice architectures.
- **Methodology:** Four-phase graph-guided multi-agent pipeline:
  1. Initial hypothesis ranking combining BARO metrics with **STRIX** (trace/topology instability, centrality, and self-latency impact via Reciprocal Rank Fusion).
  2. Pod-centric context compaction into diagnostic bundles (per-second metrics, filtered exception logs, 1-hop dependency subgraphs).
  3. Depth-bounded graph-guided parallel investigation.
  4. Remediation and incident response synthesis.
- **Dataset:** Microservice multi-modal benchmarks (including RCAEval-style architectures).
- **Evaluation Metrics:** **AC@1** (Top-1 localization accuracy) and **SURE-Score** (an SRE-guided rubric assessing practical and structural quality of RCA outputs rather than text overlap like BLEU/ROUGE).
- **Limitations:**
  - Multi-agent architecture with higher orchestration complexity and multiple LLM calls per incident.
  - Assumes rich service dependency graphs and distributed traces, which are absent or incomplete in many simpler/partially observed incidents.
  - Focuses on remediation synthesis rather than deterministic citation verification and abstention calibration under controlled evidence degradation.
- **Relevance to Causora:** Reinforces compacting noisy telemetry into structured evidence bundles and evaluating output structure rigorously instead of relying on BLEU/ROUGE or raw LLM confidence.
- **License & Reuse Conditions:** Paper/artifacts reference **CC BY 4.0**; inspect the GitHub repository's license file directly before reusing any code.

---

### 2.4 OpsLens
- **Paper / Project:** *OpsLens: Runbook-Free Root Cause Analysis via Multi-agent Collaboration and Tool Management* (`huanghy95/OpsLens`)
- **Publication Year:** 2026 (ASE 2026)
- **Research Objective:** Perform multi-modal RCA without relying on static, pre-authored incident runbooks.
- **Methodology:** Multi-agent LLM collaboration featuring two-stage dynamic tool generation and quality-focused tool management over logs, metrics, and traces.
- **Dataset:** Multi-modal AIOps benchmarks including **OpenRCA**.
- **Evaluation Metrics:** Localization precision / Top-$K$ accuracy and tool-use efficiency across agent iterations.
- **Limitations:**
  - Cold-start latency and inference cost from dynamic tool generation and multi-agent loops (unsuitable for small local 3B models on 6 GB VRAM).
  - High sensitivity to missing, unsynchronized, or noisy telemetry and LLM reasoning bottlenecks.
  - Tightly coupled to OpenRCA-style directory structures.
- **Relevance to Causora:** Motivates Causora's explicit constraint (Section 3.1 / 12) **not** to adopt a multi-agent or dynamic tool-synthesis architecture in v1, favoring transparent, deterministic Python retrieval and verification instead.
- **License & Reuse Conditions:** Not yet directly inspected in the repository; verify the root `LICENSE` file in `huanghy95/OpsLens` before any code inspection/reuse. (Causora does not reuse OpsLens code.)

---

### 2.5 SerOps
- **Paper / Project:** *SerOps* (`getserops/serops`)
- **Publication Year:** Active open-source project (2024–2026)
- **Research Objective:** Provide a self-hosted, production-oriented AI RCA service that correlates multi-modal observability signals and recent code changes to explain incidents and cut alert noise.
- **Methodology:** Periodically scans logs, infrastructure metrics, distributed traces, deployment events, and git commits/diffs to cluster noisy alerts and synthesize timelines pointing to suspect commits/authors.
- **Dataset:** Designed for live production telemetry streams rather than a static labeled benchmark.
- **Evaluation Metrics:** Operational alert clustering / incident grouping and natural-language timeline attribution (not a formal perturbation benchmark).
- **Limitations:**
  - Production-focused architecture (outside Causora's scope discipline).
  - Does not provide controlled evidence perturbation testing, selective accuracy / abstention metrics, or deterministic claim-to-evidence auditing against hidden ground truth.
- **Relevance to Causora:** Shows the practical value of including deployment/configuration-change events alongside logs and metrics in incident timelines.
- **License & Reuse Conditions:** **GNU AGPL-3.0** (with separate commercial licensing). Because AGPL-3.0 has strong copyleft network requirements and Causora targets MIT licensing, Causora will not copy code from SerOps.

---

### 2.6 LLM Abstention, Evidence Sufficiency, and Perturbation Findings (2024–2025)
Recent empirical studies on LLM troubleshooting, RAG evidence sufficiency, and AIOps reasoning failure modes highlight three findings central to Causora:
1. **Severe Over-Answering:** When evidence is missing, partial, or conflicting, LLMs frequently fabricate plausible explanations instead of abstaining (studies on evidence-sufficiency benchmarks report over-answering rates between ~65% and 91% on conflicting/insufficient evidence states).
2. **Reasoning Failure Modes on Perturbed Telemetry:** Evaluations on messy or perturbed AIOps slices uncover recurring failures including fabricated/hallucinated evidence references and failure to recognize evidential insufficiency.
3. **Model Scale Does Not Fix Abstention:** Scaling parameter count alone does not reliably teach models when evidence is insufficient; architectural separation between **deterministic verification / abstention gates** and **LLM hypothesis generation** is required.

---

## 3. Summary Gap Matrix

| System / Benchmark | Local 3B-Friendly | Deterministic Citation & Timeline Verifier | Controlled Evidence Perturbations (5 Modes) | Explicit Abstention & Selective Accuracy |
| --- | --- | --- | --- | --- |
| **OpenRCA** | No (large telemetry + agent loops) | Partial (OpenRCA 2.0 causal paths) | No | No |
| **RCAEval** | Yes (classical metrics) | N/A (ranking outputs) | No | No |
| **GALA / GALA+** | No (multi-agent + traces) | Graph constraints, not deterministic claim audit | No | No |
| **OpsLens** | No (multi-agent tool gen) | No | No | No |
| **SerOps** | Partial (prod stack) | No | No | No |
| **Causora (Target)** | **Yes** (`qwen2.5:3b` / `llama3.2:3b`) | **Yes** | **Yes** | **Yes** |

---

## 4. Phase 1 Research Verification Checklist

Before advancing to Phase 2+, verify and keep updated:
- [x] Literature metadata, datasets, metrics, and limitations recorded for OpenRCA, RCAEval, GALA, OpsLens, and SerOps.
- [x] License compatibility verified (MIT target for Causora; avoid AGPL-3.0 code copying; check individual licenses if any external dataset subset is explored in Phase 8).
- [x] Novelty boundaries stated honestly (no false claim of inventing grounded RCA or abstention).
- [ ] Optional (Phase 8): Inspect a small CC BY 4.0 RCAEval sample after synthetic pipeline & experiments are complete, subject to the 20.49 GB local disk budget.

