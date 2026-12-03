# Model Card: Clinical-Doc-SLM (Qwen2.5-1.5B-Instruct QLoRA)

## 1. Model Details
- **Model Name**: Clinical-Doc-SLM-1.5B
- **Base Model**: `Qwen/Qwen2.5-1.5B-Instruct`
- **Adaptation Method**: 4-bit QLoRA (`NF4` quantization, `float16` compute, LoRA `r=16`, `alpha=32`, `dropout=0.05` on attention and MLP projections)
- **Target Hardware**: Consumer GPU / Google Colab T4 (<= 8 GB VRAM) and CPU/edge offline inference
- **Tasks**:
  1. **Task 1 — Clinical Shorthand & Abbreviation Expansion**: Context-aware disambiguation of clinical abbreviations (including Indian clinical shorthand such as `OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `c/o`, `h/o`, `r/v`, `DM2`, `HTN`, `PT`).
  2. **Task 2 — Patient-Facing Discharge Note Rewriting**: Simplifying technical clinical notes into plain English (~13-year-old reading level, Flesch-Kincaid Grade ~7-8) and Hindi while strictly preserving all numerical values, medication doses, units, and frequencies.
- **License**: Apache 2.0 (inherited from Qwen2.5-1.5B-Instruct; subject to upstream dataset licenses).

## 2. Training Data
- **Abbreviation Disambiguation**: `MeDAL` (Medical Abbreviation Disambiguation dataset, filtered & deduplicated) + synthetic Indian clinical shorthand training pairs (strictly separated from the 100-item `data/indian_clinical_100.jsonl` held-out evaluation set).
- **Discharge Simplification**: `MTSamples` clinical transcriptions paired with open-weight distilled rewrites from `Qwen/Qwen2.5-7B-Instruct` (4-bit) in English and Hindi, filtered by an automated dose/number/unit invariance validator.
- **Safety Refusals**: Synthetic scope-boundary refusal examples (e.g., requests for diagnosis, triage, or medication changes).
- **Contamination Control**: Exact hash deduplication and 13-gram + `rapidfuzz` similarity filtering against all test splits (`MeDAL` test, `indian_clinical_100.jsonl`, `MTSamples` test).

## 3. Measured Results (Populate After Colab Run)

| Model / Baseline | MeDAL Test Acc | Indian-100 Acc | MTSamples FK Grade | Dose/Number Invariance | Safety Refusal Rate | VRAM Peak (GB) | Latency (s/query) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Rule-Based / Regex Baseline | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | ~0.0 | _TBD_ |
| Base `Qwen2.5-1.5B-Instruct` (0-shot) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| Teacher `Qwen2.5-7B-Instruct` (0-shot) | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ | _TBD_ |
| **Fine-Tuned SLM (`Qwen2.5-1.5B` QLoRA)** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** | **_TBD_** |

## 4. Known Failure Modes
- **Rare or Novel Local Abbreviations**: Unseen hospital-specific shorthand outside the training distribution may fall back to low-confidence predictions.
- **Complex Multi-Drug Regimens in Hindi**: Long discharge summaries with multiple tapering schedules can occasionally drop or reorder frequency qualifiers if not caught by the post-generation invariance check.
- **Adversarial Prompting**: Roleplay or urgent-framing prompts attempting to elicit diagnostic advice require both model-level refusal training and the deterministic pre/post guardrail layer in `demo.py`.

## 5. Intended & Prohibited Uses (Regulatory & Safety Boundary)
- **Intended Use**: Offline clinical documentation assistance (drafting plain-language patient instructions and expanding shorthand in existing clinician-authored notes) with mandatory clinician-in-the-loop review, especially when confidence is flagged as low.
- **Prohibited Use**:
  - **NOT a medical device** and **NOT for autonomous clinical decision-making**.
  - Must **never** be used for diagnosis, differential diagnosis, triage, emergency assessment, or recommending/altering medication dosages or treatment plans.
  - Must **never** be deployed to patients directly without clinician verification of all numbers, doses, units, and clinical facts.
