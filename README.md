# Causora

**Evidence-Grounded AI Root Cause Analysis & Reliability Evaluation Framework**

Causora is a local-first Python framework for investigating technical incidents, verifying whether AI-generated root cause diagnoses are supported by actual incident evidence, detecting contradictions or missing records, and abstaining when evidence is insufficient.

> **Scope Distinction:** Causora is **not** a replacement for Splunk, Datadog, Grafana, or New Relic. It evaluates the *reliability* of AI-assisted root cause analysis under controlled changes (perturbations) to incident evidence.

---

## Project Status

- **Current Phase:** Phase 1 — Foundation, Environment Setup, and Research Review
- **Development Mode:** Incremental, phase-gated engineering (`Phase 1` through `Phase 10`)

---

## Verified Local Environment (Windows 11)

| Component | Verified Value | Notes |
| --- | --- | --- |
| Python | `3.12.6` | Spec targeted 3.11; `py` launcher has no 3.11 installed, so `.venv` uses Python 3.12.6 |
| Git | `2.55.0.windows.3` | Local repository initialized in project root |
| GPU / VRAM | NVIDIA GeForce RTX 4050 Laptop (`6141 MiB`) | Driver `581.86`, CUDA `13.0` |
| Disk (`C:\`) | `20.49 GB` free / `475.83 GB` total | Keep models/datasets lean; avoid downloading multi-GB telemetry archives unnecessarily |
| Ollama | `0.32.15` | Local models available: `qwen2.5:3b` (`1.9 GB`), `llama3.2:3b` (`2.0 GB`), `qwen3:8b` (`5.2 GB`) |

---

## Hardware & Model Notes

- **Primary Models:** `qwen2.5:3b` (`1.9 GB`) and `llama3.2:3b` (`2.0 GB`) fit comfortably inside `6141 MiB` VRAM with headroom for context windows and OS display usage.
- **Secondary Stress Model:** `qwen3:8b` (`5.2 GB`) approaches the 6 GB VRAM ceiling and may partially offload to system RAM.
- **Disk Discipline:** With ~20.5 GB free on `C:\`, optional heavy dependencies such as `sentence-transformers` (and PyTorch) are deferred until after the TF-IDF retrieval baseline is built and tested.

---

## Repository Structure (Phase 1 Baseline)

```text
Causora/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── docs/
│   ├── research_review.md
│   └── architecture.md
└── tests/
    └── test_environment.py
```

Additional modules (`src/`, `app/`, `data/`, `experiments/`) will be added incrementally in Phases 2–10.

---

## Windows 11 Setup

```powershell
# 1. Create and activate the virtual environment (using Python 3.12.6)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Verify local GPU and Ollama availability
nvidia-smi
ollama --version
ollama list

# 4. Run Phase 1 environment verification tests
.\.venv\Scripts\pytest.exe -v
```

---

## Documentation

- [Research Review](docs/research_review.md) — Literature comparison (`OpenRCA`, `RCAEval`, `GALA`, `OpsLens`, `SerOps`), licenses, metrics, and Causora's positioning.
- [System Architecture](docs/architecture.md) — Module breakdown, incident & ground-truth schemas, perturbation conditions, and evaluation configurations.

---

## License

This project is licensed under the [MIT License](LICENSE).

