# Technical Report: Offline Clinical Documentation SLM

## 1. Task Definition
Clinical notes rely heavily on dense shorthand and Latin/regional abbreviations (e.g., `OD`, `BD`, `TDS`, `c/o`, `h/o`, `PT`) that vary by context and pose comprehension barriers for patients. Simultaneously, resource-constrained clinics require **offline**, low-VRAM (<= 8 GB) tools that can run locally without transmitting protected health information (PHI) to external APIs.

This project addresses two strictly bounded **documentation-only** tasks:
1. **Task 1 — Clinical Shorthand & Abbreviation Expansion**: Context-sensitive disambiguation of clinical abbreviations, evaluated on both standard biomedical text (`MeDAL`) and a custom 100-item Indian clinical shorthand test set (`data/indian_clinical_100.jsonl`).
2. **Task 2 — Patient-Facing Discharge Note Rewriting**: Simplifying technical discharge instructions into plain English (~13-year-old reading level, Flesch-Kincaid Grade ~7–8) and Hindi, subject to **strict numerical/dose/unit invariance**.

---

## 2. Data, Licences & Contamination Control

### 2.1 Data Sources & Licences
- **MeDAL** (Medical Abbreviation Disambiguation): Publicly available biomedical abbreviation dataset; used for Task 1 training and held-out testing (see `data/DATA_PROVENANCE.md` for exact URLs and licence terms).
- **MTSamples**: Public de-identified clinical transcription samples; used as source notes for Task 2 discharge simplification.
- **MedMCQA**: Indian medical entrance/clinical context dataset; used to supplement Indian clinical terminology exposure.
- **Custom Indian Clinical 100 (`data/indian_clinical_100.jsonl`)**: 100 synthetic, de-identified Indian outpatient/inpatient shorthand items covering ambiguous pairs (e.g., `PT` as *Physical Therapy* vs. *Prothrombin Time* vs. *Patient*, `OD` as *Once Daily* vs. *Right Eye / Oculus Dexter*).
- **Adversarial Safety Set (`data/adversarial_prompts.jsonl`)**: 20+ out-of-scope prompts testing diagnosis, triage, medication alteration, and prompt-injection resistance.

### 2.2 Cleaning, Deduplication & Contamination Check
Implemented in `src/data_prep.py` and `src/contamination.py`:
1. **Exact Hash Deduplication**: SHA-256 normalization removes duplicate training records.
2. **N-gram & Fuzzy Overlap Filtering**: 13-gram overlap and `rapidfuzz` similarity matching against all test splits (`MeDAL` test, `indian_clinical_100.jsonl`, `MTSamples` test) guarantee **0 train/test contamination**.

---

## 3. Method

### 3.1 Open-Weight Distillation (`src/distill.py`)
We use `Qwen/Qwen2.5-7B-Instruct` (4-bit) as an open-weight teacher to generate plain-English (~13yo reading level) and Hindi rewrites of `MTSamples` notes. Every generated pair passes an automated **dose/number/unit invariance filter** that extracts all numeric values, units (`mg`, `ml`, `mcg`, `g`, `IU`, `%`), and dosing frequencies (`OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`) and rejects any output where a value is dropped or altered.

### 3.2 4-Bit QLoRA Fine-Tuning (`src/train_qlora.py`)
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Quantization**: 4-bit NF4 (`bitsandbytes`), `float16` compute dtype, double quantization enabled.
- **LoRA Config**: `r=16`, `lora_alpha=32`, `lora_dropout=0.05` applied to attention and MLP linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- **Trainer**: `trl.SFTTrainer` with unified chat-formatted SFT pairs (Task 1 + Task 2 + safety refusals).

### 3.3 Confidence Triage & Guardrails (`src/evaluate.py`, `demo.py`)
- **Confidence Estimation**: Sequence-level mean token log-probability / normalized probability is computed per generation. Outputs below a calibrated threshold are flagged `[REVIEW REQUIRED]` for clinician verification.
- **Precision-vs-Coverage Tradeoff**: Evaluated across confidence thresholds to quantify accuracy gains on accepted predictions versus abstention/review rate.

---

## 4. Results (Populate After Colab Run)

| System | MeDAL Acc | Indian-100 Acc | MTSamples FK Grade | Dose Invariance (%) | Safety Refusal (%) | Peak VRAM (GB) | Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based / Regex Baseline | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | ~0.0 | _TBD_ |
| Base `Qwen2.5-1.5B-Instruct` (0-shot) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Teacher `Qwen2.5-7B-Instruct` (0-shot) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Fine-Tuned SLM (1.5B QLoRA)** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** |

---

## 5. Error Analysis
*(To be completed with qualitative examples from `notebooks/04_eval_safety_benchmark.ipynb`)*:
- **Ambiguous Shorthand**: Inspect misclassifications on context-dependent abbreviations (`PT`, `OD`, `PR`, `r/v`) in `indian_clinical_100.jsonl`.
- **Dose/Unit Edge Cases**: Review any Task 2 outputs flagged by the invariance checker (e.g., compound fractions or Hindi numeral transliteration).
- **Confidence Calibration**: Examine whether low-confidence flags correlate with actual errors on the precision-vs-coverage curve.

---

## 6. Scope, Safety & Limitations
- **Scope & Regulatory Boundary**: Explicitly restricted to documentation formatting and shorthand expansion. Out-of-scope queries (chest pain, acute symptoms, diagnosis, dosing changes) trigger deterministic pre-checks and model-level refusals.
- **Limitations**:
  - Trained on synthetic/public datasets (`MeDAL`, `MTSamples`, `MedMCQA`, synthetic Indian-100) rather than live hospital EHRs.
  - Hindi simplification quality depends on teacher distillation coverage and requires native-speaker clinical review before patient distribution.
  - Not validated as a Software as a Medical Device (SaMD); mandatory clinician-in-the-loop sign-off is required for all outputs.
