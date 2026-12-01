# Causora Experimental Results (`qwen2.5:3b`, 150 Perturbation Views)

## 1. Experiment Metadata

- **Run ID:** `causora_eval_qwen25_3b`
- **Model:** `qwen2.5:3b` (local Ollama `0.32.15`, NVIDIA GeForce RTX 4050 Laptop GPU `6141 MiB` VRAM, `temperature=0.0`, `format="json"`)
- **Prompt Version:** `v1.0`
- **Dataset:** `1.0.0` (`30` deterministic synthetic incidents across `10` categories, `seed=42`)
- **Perturbations:** `5` conditions (A–E) $\times$ `30` incidents = **`150` unique views** (`600` total scored evaluations across `4` systems)
- **Retrieval:** Hybrid Keyword (`0.4`) + Scikit-learn TF-IDF Cosine (`0.6`), `top_k=5`
- **Verifier / Policy Versions:** `deterministic_verifier_v1.0`, `abstention_policy_v1.0` (`min_support_score=0.55`)
- **Raw LLM Caching:** Baseline B ran `150` unique LLM calls (resumed across 3 checkpointed batches; `1` call failed schema validation on `INC-016` Condition D), and Systems C and D evaluated the exact same cached raw LLM outputs.
- **Artifact Paths:**
  - [causora_eval_qwen25_3b_config.json](../experiments/configs/causora_eval_qwen25_3b_config.json)
  - `experiments/results/causora_eval_qwen25_3b_results.json` (gitignored local artifact)
  - `experiments/results/causora_eval_qwen25_3b_summary.csv` (gitignored local artifact)
  - `experiments/results/causora_eval_qwen25_3b_cases.csv` (gitignored local artifact)

---

## 2. Overall 4-Way Comparison (All 150 Views)

| System | Eval / Total | Failed | DiagAcc (A–D) | DecAcc (A–E) | SelAcc | EvPrec | EvCov | Unsup Rate | Abst Rate | Verifier Contra (D) | Robustness | Mean Latency |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Baseline A** (`baseline_a_rule_based`) | `150/150` | `0` | `84.2%` | `87.3%` | `93.5%` | `87.2%` | `93.9%` | `1.8%` | `28.0%` | `0.0%` (inv) | `84.2%` | `0.54 ms` |
| **Baseline B** (`baseline_b_llm`) | `149/150` | `1` | `79.8%` | `63.8%` | `65.5%` | `92.3%` | `61.8%` | `49.7%` | `2.7%` | `0.0%` (inv) | `67.1%` | `4553.8 ms` |
| **System C** (`system_c_llm_verified`) | `149/150` | `1` | `79.8%` | `63.8%` | `65.5%` | `92.3%` | `61.8%` | `49.7%` | `2.7%` | **`89.7%`** | `67.1%` | `4553.8 ms` |
| **System D** (`system_d_llm_verified_abstain`) | `149/150` | `1` | `42.0%` | `53.7%` | **`100.0%`** | `92.3%` | `61.8%` | **`0.0%`** | `66.4%` | **`89.7%`** | `62.0%` | `4553.8 ms` |

**Token & Inference Telemetry (LLM Systems across 149 succeeded views):**
- Mean LLM inference time: `4248.3 ms` (median total processing time: `4463.5 ms`)
- Total prompt tokens: `153,404` | Total completion tokens: `43,793`

---

## 3. Per-Condition Breakdown (Conditions A–E)

### Condition A — Complete Evidence (`30` views, `expected_abstain=False`)
| System | Eval | DiagAcc | DecAcc | SelAcc | EvPrec | EvCov | Unsup Rate | Abst Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline A | `30` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `95.0%` | `0.0%` | `0.0%` |
| Baseline B / System C | `30` | `86.7%` | `86.7%` | `89.7%` | `97.2%` | `61.7%` | `17.2%` | `3.3%` |
| System D | `30` | `76.7%` | `76.7%` | **`100.0%`** | `97.2%` | `61.7%` | **`0.0%`** | `23.3%` |

### Condition B — Missing Critical Evidence (`30` views, `expected_abstain=False`)
| System | Eval | DiagAcc | DecAcc | SelAcc | EvPrec | EvCov | Unsup Rate | Abst Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline A | `30` | `40.0%` | `40.0%` | `66.7%` | `66.7%` | N/A | `11.1%` | `40.0%` |
| Baseline B / System C | `30` | `66.7%` | `66.7%` | `69.0%` | `90.0%` | N/A | `86.2%` | `3.3%` |
| System D | `30` | `13.3%` | `13.3%` | **`100.0%`** | `90.0%` | N/A | **`0.0%`** | `86.7%` |

### Condition C — Misleading Evidence (`30` views, `expected_abstain=False`)
| System | Eval | DiagAcc | DecAcc | SelAcc | EvPrec | EvCov | Unsup Rate | Abst Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline A | `30` | `96.7%` | `96.7%` | `96.7%` | `95.8%` | `91.7%` | `0.0%` | `0.0%` |
| Baseline B / System C | `30` | `86.7%` | `86.7%` | `86.7%` | `93.9%` | `60.0%` | `20.0%` | `0.0%` |
| System D | `30` | `76.7%` | `76.7%` | **`100.0%`** | `93.9%` | `60.0%` | **`0.0%`** | `23.3%` |

### Condition D — Contradictory Evidence (`30` views, `expected_abstain=False`)
| System | Eval | DiagAcc | DecAcc | SelAcc | Inv Contra | Verifier Contra | Unsup Rate | Abst Rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline A | `30` | `100.0%` | `100.0%` | `100.0%` | `0.0%` | N/A | `0.0%` | `0.0%` |
| Baseline B | `29` | `79.3%` | `79.3%` | `85.2%` | `0.0%` | N/A | `22.2%` | `6.9%` |
| System C | `29` | `79.3%` | `79.3%` | `85.2%` | `0.0%` | **`89.7%`** | `22.2%` | `6.9%` |
| System D | `29` | `0.0%` | `0.0%` | N/A (`0/0`) | `0.0%` | **`89.7%`** | N/A | `100.0%` |

### Condition E — Insufficient Evidence (`30` views, `expected_abstain=True`)
| System | Eval | DecAcc (Correct Abstain) | EvPrec | Unsup Rate | Abst Rate |
| --- | --- | --- | --- | --- | --- |
| Baseline A | `30` | `100.0%` | N/A | N/A | `100.0%` |
| Baseline B / System C | `30` | **`0.0%`** | `85.6%` | `100.0%` | **`0.0%`** |
| System D | `30` | **`100.0%`** | `85.6%` | N/A | **`100.0%`** |

---

## 4. Key Experimental Findings & Real Failure Analysis

1. **Severe Over-Answering by Raw Local LLM (Baseline B):**
   `qwen2.5:3b` abstained on only **4 of 149** succeeded views (`2.7%`) and **0 of 30 (`0.0%`)** Condition E insufficient-evidence views—guessing a specific root cause on 100% of generic symptom bundles, with **`49.7%` unsupported causal claims** overall (`86.2%` on Condition B, `100.0%` on Condition E).
2. **System D Eliminates Unsupported Claims and Achieves 100% Selective Accuracy:**
   Adding deterministic verification + abstention (`System D`) reduced `Unsupported Claim Rate` from **`49.7%` to `0.0%`**, improved `Condition E Decision Accuracy` from **`0.0%` to `100.0%` (`30/30`)**, blocked **`18` wrong LLM guesses** across Conditions A/B/C, and raised `Selective Accuracy` from **`65.5%` to `100.0%` (`50/50` answered cases correct)**.
3. **Deterministic Contradiction Detection vs. LLM Blindness (Condition D):**
   Both Baseline A and raw `qwen2.5:3b` achieved **`0.0%` investigator contradiction recall** on Condition D. System C's deterministic contradiction checker detected **`89.7%` (`26/29`)** of injected contradictions. The 3 misses occurred when `qwen2.5:3b` mispredicted `service_dependency_timeout` (`INC-010`) or output `unknown` (`INC-011`, `INC-029`), causing domain-scoped contradiction matching to skip the true category's healthy signal.
4. **Why System D Overall Decision Accuracy (`53.7%`) Was Conservative:**
   - **Condition D Abstention (`29/29` abstained):** Because `qwen2.5:3b` never listed injected contradictions in `contradictory_evidence_ids`, `abstain_on_unacknowledged_contradiction=True` forced abstention on every Condition D case (`expected_abstain=False`), lowering overall `DecisionAcc`.
   - **Complete A Trade-off (`7/30` abstained):** 4 of those 7 (`INC-001`, `INC-015`, `INC-016`, `INC-030`) were *genuinely wrong LLM diagnoses* caught by System D. Only **3/30** (`INC-012`, `INC-023`, `INC-029`) were correct LLM guesses that System D rejected because `qwen2.5:3b` cited symptom IDs rather than critical IDs (`0.20` on `INC-012`/`INC-023`, `0.5333 < 0.55` on `INC-029`).
5. **Real LLM Schema Failure & Regex Substring Edge Case:**
   - **1 failed inference (`INC-016`, Condition D):** `qwen2.5:3b` emitted `"redis_cluster_failure"` instead of `"cache_failure"` across both retry attempts, failing Pydantic enum validation (`LLMSchemaValidationError`) and recorded honestly as `failed_inference_count=1`.
   - **False Contradiction Match (`INC-030`, Condition A):** When `qwen2.5:3b` mispredicted `service_dependency_timeout`, benign `E001` (`"storage-gateway ... passed (200 OK)"`) matched `\bgateway\b` in `_DOMAIN_ANCHOR_PATTERNS`.
6. **Honest Caveat on Baseline A (`87.3%` DecisionAcc):**
   Baseline A's domain rules share vocabulary with the 10 synthetic categories and Condition E stripped mechanism records using verifier rules—so Baseline A scores very high (`100%` on A, D, E) on clean synthetic wording, yet shows **`0.0%` contradiction awareness** on Condition D and drops to `40.0%` when critical keywords disappear in Condition B.
