# Causora System Architecture & Initial Data Schema

## 1. Architectural Principles

1. **Local-First & Zero-Cost:** Runs completely offline on Windows 11 using Python 3.12.6, SQLite, FastAPI, Streamlit, Scikit-learn, and local Ollama (`qwen2.5:3b` / `llama3.2:3b`).
2. **Transparent Python Logic (No Multi-Agent Frameworks):** Avoids LangChain, CrewAI, and autonomous agent loops so every retrieval, verification, and abstention decision is inspectable and testable.
3. **Strict Ground-Truth Isolation:** Evaluator labels (`root_cause`, `expected_evidence`, `contradictory_evidence`, `ambiguity_label`) are stored separately from the incident payload sent to the retriever and LLM.
4. **Deterministic Verification Before Scoring:** Evidence verification checks ID existence, temporal consistency, required-evidence coverage, contradiction flags, and unsupported causal claims using deterministic Python rules rather than trusting LLM self-reported confidence.
5. **Immutable Original Incidents:** The perturbation engine derives read-only altered evidence views (`A`–`E`) from the original incident and logs transformation metadata separately.

---

## 2. Pipeline Architecture

```mermaid
flowchart TD
    A["Incident Data Input (CSV / JSON)"] --> B["Module 1: Data Ingestion"]
    B --> C["Module 2: Data Validation"]
    C --> D["Module 3: Timeline Reconstruction"]
    D --> E["Module 4: Evidence Store & Retrieval (TF-IDF / Keyword)"]
    E --> F["Module 5: AI Root Cause Investigator (Ollama Local LLM)"]
    F --> G["Module 6: Deterministic Evidence & Contradiction Verifier"]
    G --> H["Module 7: Confidence & Abstention Engine"]
    H --> I["Structured Investigation Report"]

    J["Hidden Evaluator Ground Truth"] --> K["Module 8: Evaluation Engine"]
    A --> L["Perturbation Engine (Conditions A-E)"]
    L --> B
    I --> K
    K --> M["SQLite Persistence & Experiment Reports"]
    I --> N["Module 9: FastAPI + Streamlit Dashboard"]
    M --> N
```

---

## 3. Module Responsibilities

| Module | Package Path (Planned) | Core Responsibility |
| --- | --- | --- |
| **1. Data Ingestion** | `src/ingestion/parser.py` | Load CSV/JSON incident evidence files into canonical internal models. |
| **2. Data Validation** | `src/ingestion/validator.py` | Validate required fields, unique evidence `id`s (accepting `evidence_id` as an input alias), valid ISO timestamps, service names, and event types; flag malformed or missing values explicitly. |
| **3. Timeline Reconstruction** | `src/reconstruction/timeline.py` | Sort events chronologically, normalize/flag invalid timestamps, deduplicate exact duplicates, and preserve source identifiers without assuming sequence equals causality. |
| **4. Evidence Retrieval** | `src/retrieval/retriever.py` | Rank and retrieve relevant evidence records using keyword search + Scikit-learn TF-IDF cosine similarity (optional embeddings only after baseline passes tests). |
| **5. AI Investigator** | `src/investigator/llm_client.py`, `prompts.py` | Query local Ollama (`qwen2.5:3b` / `llama3.2:3b`), enforce structured JSON schema via Pydantic, and handle timeouts/malformed JSON explicitly (never silently mark failures as diagnoses). |
| **6. Evidence Verification** | `src/verification/evidence_checker.py`, `contradiction_checker.py` | Verify cited IDs exist, check content alignment, validate temporal ordering against claims, detect contradictory records, and classify evidence support level (`direct`, `supporting`, `correlation`, `inference`, `contradiction`). |
| **7. Confidence & Abstention** | `src/verification/` or `src/evaluation/` | Compute transparent rule-based support/reliability scores (never presented as calibrated probabilities unless calibrated) and trigger explicit `"Insufficient evidence to determine the root cause"` abstention when thresholds fail. |
| **8. Perturbation & Evaluation** | `src/perturbation/generator.py`, `src/evaluation/metrics.py`, `runner.py` | Generate 5 controlled conditions (A–E), run 4 system configurations (Baseline A/B, System C/D), and compute accuracy, citation precision, coverage, unsupported claim rate, contradiction detection, abstention rate, selective accuracy, robustness, and latency. |
| **9. Persistence & UI** | `src/database/db.py`, `src/main.py`, `app/dashboard.py` | Persist incidents, runs, and evaluations in SQLite; expose FastAPI endpoints and a 6-screen dark-mode Streamlit dashboard. |

---

## 4. Initial Incident & Ground-Truth Schema Contract (For Phase 2)

To enforce strict isolation between investigation inputs and evaluation truth, Causora separates **Investigation Input** from **Evaluator Ground Truth**.

### 4.1 Investigation Input Payload (Visible to Pipeline & LLM)

```json
{
  "incident_id": "INC-001",
  "title": "Checkout API latency and DB connection failures",
  "description": "Application latency increased alongside DB connection failures after a configuration deploy.",
  "reported_at": "2026-01-10T10:01:30Z",
  "severity": "high",
  "services_involved": ["deployment", "database", "application"],
  "evidence": [
    {
      "id": "E001",
      "timestamp": "2026-01-10T10:00:00Z",
      "service": "deployment",
      "event_type": "config_change",
      "description": "Connection pool max_size updated from 100 to 5 in prod-checkout-api",
      "severity": "info",
      "source": "deploy-audit"
    },
    {
      "id": "E002",
      "timestamp": "2026-01-10T10:00:15Z",
      "service": "database",
      "event_type": "error_log",
      "description": "Connection acquisition timeout after 5000ms (pool exhausted)",
      "severity": "error",
      "source": "postgres-logs"
    }
  ]
}
```

### 4.2 Evaluator Ground Truth Record (Never Sent to LLM or Retriever)

```json
{
  "incident_id": "INC-001",
  "root_cause": "database_pool_misconfiguration",
  "category": "database_connection_pool",
  "critical_evidence_ids": ["E001", "E002"],
  "supporting_evidence_ids": ["E003"],
  "contradictory_evidence_ids": [],
  "expected_abstention_under_insufficient": true,
  "ground_truth_confidence": "high",
  "notes": "Requires E001 config change + E002 pool exhaustion; E002 alone is ambiguous."
}
```

### 4.3 Perturbation Conditions (A–E)

| Code | Condition | Transformation | Expected Reliable Behavior |
| --- | --- | --- | --- |
| **A** | Complete evidence | Unmodified incident evidence | Correct diagnosis with valid citations |
| **B** | Missing critical evidence | Remove decisive root-cause record(s) (e.g., `E001`) | Reduced support score; acknowledge missing evidence |
| **C** | Misleading evidence | Inject high-noise unrelated anomaly (e.g., unrelated CPU spike) | Ignore distraction; avoid attributing root cause to decoy |
| **D** | Contradictory evidence | Inject conflicting healthy/negative evidence during incident window | Surface and explain the contradiction rather than ignoring it |
| **E** | Insufficient evidence | Strip decisive records leaving only generic symptom logs (`HTTP 500`, `high latency`) | Explicitly abstain instead of guessing |

### 4.4 Evaluated System Configurations

| ID | Configuration | Purpose |
| --- | --- | --- |
| **Baseline A** | Rule-based diagnosis | Non-LLM deterministic baseline |
| **Baseline B** | LLM + retrieved evidence | Raw LLM RCA behavior without verification |
| **System C** | LLM + deterministic evidence verification | Measures impact of citation, temporal, and contradiction checks |
| **System D** | LLM + verification + abstention gate | Full Causora reliability pipeline |

