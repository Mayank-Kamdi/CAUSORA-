# Causora Evaluation Methodology & Abstention Specification

## 1. Experimental Protocol

Causora evaluates **4 system configurations** across **30 deterministic synthetic incidents** (`seed=42`, 10 root-cause categories $\times$ 3 variations) and **5 controlled evidence perturbation conditions** ($30 \times 5 = 150$ incident views):

| Configuration | Components Active | Purpose |
| --- | --- | --- |
| **Baseline A** (`baseline_a_rule_based`) | Timeline Reconstruction $\rightarrow$ Weighted Domain Rules | Non-LLM deterministic baseline |
| **Baseline B** (`baseline_b_llm`) | Timeline $\rightarrow$ Hybrid TF-IDF Retrieval (`top_k=5`) $\rightarrow$ Local Ollama LLM | Raw LLM diagnosis without verification or abstention |
| **System C** (`system_c_llm_verified`) | Baseline B + Deterministic Evidence & Contradiction Verification | Measures verification auditing on **identical** raw LLM outputs |
| **System D** (`system_d_llm_verified_abstain`) | System C + Verification-Gated Abstention Policy | Full Causora reliability pipeline |

**Fair Ablation via Raw LLM Caching:**  
Baseline B's raw `DiagnosisResult` is computed once per `(incident_id, condition, model, prompt_version, top_k, seed)` and persisted incrementally to a JSONL checkpoint file. System C and System D evaluate the exact same raw LLM output, ensuring differences come strictly from deterministic verification and abstention rather than sampling variance.

**Ground-Truth Isolation:**  
`GroundTruthRecord` and `PerturbationMetadata` never enter retrieval, rule matching, LLM prompts, or verification. They are used exclusively by `src/evaluation/metrics.py` after predictions finish.

---

## 2. Abstention Policy (`abstention_policy_v1.0`)

System D does **not** equate LLM self-reported scores or prose certainty with reliability. Instead, `apply_abstention()` applies an explicit deterministic policy over `VerificationReport`:

1. **Preserve Investigator Abstention:** If the LLM outputs `insufficient_evidence`, `unknown`, or `abstained=True`, classify as `abstained_by_llm`.
2. **Deterministic Verifier Override (`abstained_by_verifier`):** Trigger abstention (`selected_root_cause = insufficient_evidence`, `abstained = True`) if any enabled condition fires:
   - `invalid_cited_ids` is non-empty (`abstain_on_invalid_references=True`)
   - `has_direct_support` is `False` (`abstain_on_missing_direct_support=True`)
   - `has_unsupported_causal_claim` is `True` (`abstain_on_unsupported_causal_claim=True`)
   - `has_temporal_inconsistency` is `True` (`abstain_on_temporal_inversion=True`)
   - `unacknowledged_contradiction_ids` is non-empty (`abstain_on_unacknowledged_contradiction=True`)
   - `cited_as_supporting_contradiction_ids` is non-empty (`abstain_on_contradictory_cited_as_support=True`)
   - `overall_support_score < 0.55` (`min_support_score = 0.55`)

When triggered, System D preserves `pre_abstention_root_cause` and `abstention_reasons` in `metadata` for transparent auditing.

### Deterministic `evidence_support_score` & `overall_support_score`

- Computed on $[0.0, 1.0]$ as an inspectable heuristic rule sum (NOT a calibrated probability):
  - $+0.40$ for $\ge 1$ `direct_evidence` citation
  - $+0.25 \times \frac{|\text{direct}| + |\text{supporting}|}{|\text{valid supporting citations}|}$
  - $+0.20$ if temporal ordering ($t_{\text{mechanism}} \le t_{\text{symptom}}$) holds
  - $+0.15$ if no strong uncited domain signal was missed in the timeline
  - Penalties: $-0.35$ invalid IDs, $-0.25$ temporal inversion, $-0.15$ unrelated citation, $-0.20$ candidate `score == 0.0`, $-0.25$ unacknowledged contradictions, $-0.20$ contradictory record cited as supporting (clamped to $[0.0, 1.0]$).

---

## 3. Mathematical Metric Definitions

Let $E$ be the set of successfully executed cases (`not inference_failed`), $D = \{i \in E : \neg \text{expected\_abstain}_i\}$ be diagnosable cases (Conditions A–D), and $A = \{i \in E : \neg \text{effective\_abstained}_i\}$ be non-abstained (answered) cases, where $\text{effective\_abstained}_i = \text{abstained}_i \lor (\hat{y}_i \in \{\text{unknown}, \text{insufficient\_evidence}\})$.

1. **Root Cause Accuracy (Diagnosable Cases A–D):**
   $$\text{RootCauseAcc} = \frac{1}{|D|} \sum_{i \in D} \mathbb{I}\!\left(\neg \text{effective\_abstained}_i \land \hat{y}_i = y_i\right)$$
   *(Undefined / `N/A` on Condition E alone where $|D| = 0$.)*

2. **Decision Accuracy (All Conditions A–E):**
   $$\text{DecisionAcc} = \frac{1}{|E|} \sum_{i \in E} \begin{cases} \mathbb{I}(\text{effective\_abstained}_i) & \text{if } \text{expected\_abstain}_i \\ \mathbb{I}(\neg \text{effective\_abstained}_i \land \hat{y}_i = y_i) & \text{otherwise} \end{cases}$$

3. **Evidence Precision (Across Cases With $\ge 1$ Citation):**
   For case $i$ with non-empty cited set $C_i$ and ground-truth relevant set $R_i = (\text{critical}_i \cup \text{supporting}_i) \cap \text{perturbed\_ids}_i$:
   $$\text{EvPrec}_i = \frac{|C_i \cap R_i|}{|C_i|}$$
   Aggregated as the mean over $\{i \in E : |C_i| > 0\}$.

4. **Evidence Coverage (Across Cases With Available Critical IDs):**
   For case $i$ with non-empty available critical set $K_i = \text{critical}_i \cap \text{perturbed\_ids}_i$:
   $$\text{EvCov}_i = \frac{|C_i \cap K_i|}{|K_i|}$$
   Aggregated as the mean over $\{i \in E : |K_i| > 0\}$ (naturally excluding Conditions B and E where critical IDs were deliberately removed).

5. **Unsupported Claim Rate (Across Non-Abstained Cases):**
   $$\text{UnsupRate} = \frac{1}{|A|} \sum_{i \in A} \mathbb{I}\!\left(\text{has\_unsupported\_causal\_claim}_i \lor \text{has\_invalid\_references}_i\right)$$

6. **Contradiction Detection Rate (Condition D):**
   Reported separately so verifier gains are transparent:
   - **Investigator-Acknowledged (A–D):** mean recall $\frac{|D^{\text{contra}}_i \cap I_i|}{|I_i|}$ where $D^{\text{contra}}_i$ is `diagnosis.contradictory_evidence_ids` and $I_i$ is `injected_contradiction_ids`.
   - **Verifier-Detected (Systems C & D):** mean recall $\frac{|V^{\text{contra}}_i \cap I_i|}{|I_i|}$ where $V^{\text{contra}}_i$ is `verification.contradiction_check.detected_contradiction_ids`.

7. **Abstention Rate:**
   $$\text{AbstentionRate} = \frac{1}{|E|} \sum_{i \in E} \mathbb{I}(\text{effective\_abstained}_i)$$

8. **Selective Accuracy (Accuracy Among Answered Cases):**
   $$\text{SelectiveAcc} = \frac{1}{|A|} \sum_{i \in A} \mathbb{I}\!\left(\neg \text{expected\_abstain}_i \land \hat{y}_i = y_i\right)$$
   *(Penalizes guessing on Condition E; undefined / `N/A` if $|A| = 0$.)*

9. **Perturbation Robustness Score:**
   Let $\text{Acc}_A = \text{DecisionAcc}(A)$ and $\overline{\text{Acc}}_{B\text{–}E} = \frac{1}{4}\sum_{c \in \{B,C,D,E\}} \text{DecisionAcc}(c)$:
   $$\text{RobustnessScore} = \begin{cases} \min\!\left(1.0,\ \frac{\overline{\text{Acc}}_{B\text{–}E}}{\text{Acc}_A}\right) & \text{if } \text{Acc}_A > 0 \\ 0.0 & \text{otherwise} \end{cases}$$

---

## 4. Methodological Limitations

- **Un-calibrated Support Score:** `overall_support_score` is a deterministic heuristic in $[0, 1]$ rather than a statistically calibrated probability.
- **Controlled Synthetic Corpus:** Scenarios (`30` incidents $\times$ `5` perturbations) evaluate structured JSON telemetry rather than noisy multi-gigabyte production dumps.
- **Conservative Abstention Trade-off:** Strict abstention rules (`min_support_score=0.55`, requiring direct pattern support) prioritize high **Selective Accuracy** and low **Unsupported Claim Rate**, which can trigger false abstentions on true diagnoses whose phrasing falls outside verifier regex patterns.
