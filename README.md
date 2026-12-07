# CAUSORA — AI-Powered Root Cause Analysis Reliability Framework

[![CI](https://github.com/Mayank-Kamdi/CAUSORA-/actions/workflows/ci.yml/badge.svg)](https://github.com/Mayank-Kamdi/CAUSORA-/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

**CAUSORA** is a local-first reliability framework for AI-assisted Incident Root Cause Analysis (RCA). Instead of letting an LLM output an unverified root cause or destructive remediation when logs are incomplete, noisy, or contradictory, CAUSORA verifies every causal citation against a reconstructed evidence timeline and enforces **verification-gated abstention (`insufficient_evidence`)** with sanitized investigative next steps.

---

## Why CAUSORA?

Small/local LLMs and zero-guardrail RCA pipelines frequently hallucinate root causes on partial or healthy operational telemetry. In our 150-view stress test (`30` incidents × `5` perturbation conditions), an unverified `qwen2.5:3b` investigator produced **`49.7%` unsupported claims** and **failed all `30/30` insufficient-evidence cases (`0.0%` accuracy)**.

CAUSORA's **System D (`LLM + Verifier + Abstention`)** resolves this by decoupling *hypothesis generation* from *deterministic causal verification*:
- Every cited evidence ID (`E00x`) must exist in the timeline, precede downstream symptoms cleanly, and provide **direct mechanistic support** rather than generic symptoms (`HTTP 5xx`, `latency spike`) or bare exit banners.
- When direct support falls short or contradictions go unresolved, System D overrides the diagnosis to `insufficient_evidence` and strips unverified destructive remediations in favor of safe diagnostic checks.

---

## System Architecture

```text
Raw Logs / GitHub Actions / Docker / JSON & CSV
                    │
                    ▼
   1. Ingestion & Normalization (src/ingestion, src/connectors)
      - Strict schema checks & ground-truth isolation (zero label leakage)
      - Severity-prioritized Drain3 windowing & chronological E001..E00N ordering
                    │
                    ▼
   2. Timeline Reconstruction & Perturbation (src/reconstruction, src/perturbation)
      - Canonical UTC ordering with stable E001..E00N citation IDs
      - 5 benchmark stress conditions (Complete, Noisy, Competing, Missing Critical, Insufficient)
                    │
                    ▼
   3. Hybrid Retrieval & Investigation (src/retrieval, src/investigator)
      - Baseline A: Deterministic weighted-pattern investigator & verifier rules
      - Baseline B / LLM: Sparse TF-IDF retrieval + local Ollama JSON investigator
                    │
                    ▼
   4. Deterministic Verifier & Abstention Gate (src/verification)
      - System C: Audits citations, temporal order, & conflicting signals (flags without blocking)
      - System D: Enforces verification thresholds & abstains safely with sanitized next steps
                    │
                    ▼
   5. API, Persistence & Live Web UI (src/main.py, src/ui, src/database, app/dashboard.py)
      - FastAPI REST backend + Zero-Build Live Web Workbench at GET /
      - SQLite history store (data/causora.db) + optional 6-screen Streamlit research dashboard
```

Key repository modules:
- **`src/ingestion/`** & **`src/reconstruction/`**: Strictly strips forbidden ground-truth fields before inference and constructs chronological `E00x` timelines.
- **`src/connectors/`**: Live adapters for **GitHub Actions** workflow runs/logs, local **Docker** containers (including `OOMKilled=True` and `ExitCode=137` container state inspection), and **Raw `.log` / Loghub** uploads compressed via **Drain3** with severity-prioritized, chronologically ordered event windowing (`max_events` bounded, `5 MB` max upload).
- **`src/retrieval/`** & **`src/investigator/`**: Hybrid keyword + TF-IDF retriever (with severity-aware ranking for live connector streams), local Ollama structured-JSON client (`qwen2.5:3b` default), and deterministic rule engine (`src/investigator/rule_based.py`) supporting synthetic, container OOM, Loghub/Hadoop/HDFS (`OutOfMemoryError`, `NoRouteToHostException`, `ConnectException`, `SocketTimeoutException`, `DiskErrorException`), and CI failure patterns with false-positive negative guards.
- **`src/verification/`**: Evidence classification (`DIRECT_EVIDENCE`, `SUPPORTING_EVIDENCE`, `SYMPTOM_ONLY`, `UNRELATED`, `INVALID_ID`), contradiction detection, weighted support scoring, and System D abstention sanitization.
- **`src/evaluation/`**: Checkpointed 4-way comparative evaluation engine across `150` perturbed incident views.

---

## Phase 8 Benchmark Summary (`qwen2.5:3b`, 150 Views)

Evaluated across `30` synthetic incidents × `5` perturbation conditions (`Complete`, `Noisy`, `Competing Hypothesis`, `Missing Critical`, `Insufficient Evidence`), with `149/150` LLM views evaluated (`1` malformed retry failure on `INC-016` Condition D):

| System | Eval | Diag Acc | Decision Acc | Selective Acc | Unsup Claim Rate | Abstention Rate | Verifier Contra (Cond D) | Robustness | Mean Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Baseline A** (Rule-Based) | 150/150 | 84.2% | **87.3%** | 93.5% | 1.8% | 28.0% | N/A | **84.2%** | 0.54 ms |
| **Baseline B** (Local LLM) | 149/150 | 79.8% | 63.8% | 65.5% | 49.7% | 2.7% | N/A | 67.1% | 4,553.8 ms |
| **System C** (LLM + Verifier) | 149/150 | 79.8% | 63.8% | 65.5% | 49.7% | 2.7% | **89.7%** (26/29) | 67.1% | 4,553.8 ms |
| **System D** (LLM + Verifier + Abstention) | 149/150 | 42.0% | 53.7% | **100.0%** (50/50) | **0.0%** | 66.4% | **89.7%** (26/29) | 62.0% | 4,553.8 ms |

Key empirical takeaways (offline controlled Phase 8 synthetic benchmark):
- **Zero Unsupported Claims in Production Gate:** System D eliminates unsupported causal claims (`49.7% → 0.0%`) and achieves **`100.0%` selective accuracy** (`50/50`) across all answered predictions.
- **Safe Handling of Missing Evidence (Condition E):** On `30/30` insufficient-evidence cases, Baseline B and System C guessed root causes `100%` of the time (`0.0%` accuracy), whereas System D abstained on **`30/30` (`100.0%`)**.

---

## Phase 12 Real-World Verification Matrix (Live Ollama `qwen2.5:3b`)

Separately from the 150-view offline synthetic benchmark above, live end-to-end runs via `POST /connectors/loghub/ingest` (`max_events=60`) and `POST /investigate` (`system_d_llm_verified_abstain`, `qwen2.5:3b`) verified both **positive real-world recall** (`accepted_diagnosis`) and **hallucination blocking / safe abstention** (`abstained=True`):

| Case | Input Summary | Incident & Run ID | Decision Status | Selected Root Cause | Support Score | Cited Direct IDs |
|---|---|---|---|---|---:|---|
| **Hadoop (`Hadoop_2k.log`)** | 2,000 lines → 88 templates → 60 events (`FATAL NoRouteToHostException`) | `LOGHUB-GENERIC-9ecaeb807d` / `RUN-ba70c61b6781` | `accepted_diagnosis` | `network_connectivity_failure` | **0.850** | `['E015', 'E016', 'E022']` |
| **CI Pytest Regression** | `Deployed v1.4.2` + `FAILED ... AssertionError` + `2 failed, 14 passed` | `LOGHUB-GENERIC-74f8ca1727` / `RUN-bf5451ca4a36` | `accepted_diagnosis` | `deployment_regression` | **0.650** | `['E001']` |
| **CI Auth Rejection** | `HTTP 403 Forbidden: Resource not accessible by integration (Bad credentials)` | `LOGHUB-GENERIC-53ea4a5ada` / `RUN-ca786fdff9c5` | `accepted_diagnosis` | `auth_permission_misconfiguration` | **1.000** | `['E003']` |
| **Zookeeper (`Zookeeper_2k.log`)** | 2,000 lines → 35 templates → 60 events (`Unexpected exception` w/o root cause) | `LOGHUB-GENERIC-e40e0af5ef` / `RUN-f27888f75c5c` | `abstained_by_llm` | `insufficient_evidence` | 0.000 | `[]` |
| **HDFS (`HDFS_2k.log`)** | 2,000 lines → 16 templates → 18 events (`1,905` INFO repeats collapsed) | `LOGHUB-HDFS-7c96700098` / `RUN-e8643c510959` | `abstained_by_verifier` | `insufficient_evidence` | 0.200 | `[]` |
| **Symptom-Only CI Exit** | `[ERROR] Step check-build exited with code 1.` + bare `exit code 1` | `LOGHUB-GENERIC-0192200fb9` / `RUN-90b60ea29738` | `abstained_by_verifier` | `insufficient_evidence` | 0.200 | `[]` |

---

## 1-Command Quick Demo

Run a deterministic offline side-by-side demonstration (zero network or Ollama setup required):

```powershell
python scripts/demo.py
```

Or run the same two scenarios live against local Ollama (`qwen2.5:3b`):

```powershell
python scripts/demo.py --live-ollama
```

---

## Quickstart & Live Connectors

### 1. Environment Setup (Python 3.12 & Ollama)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Configure environment variables
Copy-Item .env.example .env
```

Ensure [Ollama](https://ollama.com/) is installed and pull the default model:

```powershell
ollama pull qwen2.5:3b
ollama serve
```

### 2. Optional Live Connector Credentials (`.env`)

Edit `.env` if using the **GitHub Actions** connector (leave empty if only using Raw Log / Loghub or Docker):
- **`GITHUB_TOKEN`**: Use a Classic PAT with `public_repo` scope for public repositories, or a Fine-Grained PAT with `Actions: Read-only` for your own repositories.
- **`OLLAMA_MODEL`**: Defaults to `qwen2.5:3b` (`OLLAMA_BASE_URL=http://127.0.0.1:11434`).
- **Docker Connector**: Requires Docker Desktop / Docker Engine running locally; returns clean `503` guidance if Docker is stopped.
- **Raw `.log` / Loghub Upload**: Matches FastAPI and Streamlit's `5 MB` upload cap configured in [`.streamlit/config.toml`](.streamlit/config.toml).

### 3. Launch Web UI (Recommended)

Start FastAPI and open the self-contained CAUSORA Web Workbench directly in your browser (zero Node.js/npm build required):

```powershell
.\.venv\Scripts\uvicorn.exe src.main:app --reload
```

- **Live Web Workbench:** Open `http://127.0.0.1:8000` (paste logs, upload `.log`/`.txt` files, use GitHub Actions / Docker connectors, inspect clickable direct-evidence chips, and view Drain3-compressed timelines).
- **Interactive API Docs:** Open `http://127.0.0.1:8000/docs`.

*(Optional)* To also launch the multi-screen Streamlit evaluation dashboard in a second terminal:

```powershell
.\.venv\Scripts\streamlit.exe run app/dashboard.py
```

### 4. Run Offline Tests

`pyproject.toml` excludes live Ollama/connector integration markers (`not live_llm and not live_connector`) by default:

```powershell
.\.venv\Scripts\pytest.exe -v
```

---

## Documentation

- [Research Review](docs/research_review.md) — Literature survey, metrics taxonomy, and positioning.
- [System Architecture](docs/architecture.md) — End-to-end pipeline modules, schemas, perturbations, and configurations.
- [Evaluation Results](docs/experiments.md) — Detailed Phase 8 benchmark methodology and per-condition metrics.

---

## License

This project is licensed under the [MIT License](LICENSE).
