# Offline Clinical Documentation Assistant (SLM-Healthcare)

An offline-capable, <=8 GB VRAM Small Language Model (SLM) system built on **Qwen/Qwen2.5-1.5B-Instruct** with **4-bit QLoRA** for clinical documentation assistance:

1. **Task 1 — Clinical Shorthand & Abbreviation Expansion**: Context-aware disambiguation of clinical abbreviations, with dedicated coverage of Indian clinical shorthand (`OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `c/o`, `h/o`, `r/v`, `DM2`, `HTN`, `PT`, etc.).
2. **Task 2 — Patient-Facing Discharge Note Rewriting**: Translating technical discharge notes into plain English (~13-year-old reading level) and Hindi while strictly preserving all medication doses, numbers, units, and frequencies.

> **Safety & Regulatory Notice**: This tool is a **documentation assistant only**. It is **not** a medical device and must never be used for diagnosis, triage, or treatment recommendations. All outputs—especially low-confidence or flagged outputs—require clinician review.

---

## Architecture Overview

```
+-------------------------------------------------------------------+
|                     Clinical Input (Text)                         |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|  1. Scope-Limit Guardrail (Pre-Check)                             |
|     Refuses diagnostic, triage, or prescribing queries            |
+---------------------------------+---------------------------------+
                                  | (In-scope documentation task)
                                  v
+-------------------------------------------------------------------+
|  2. Qwen2.5-1.5B-Instruct + 4-bit QLoRA Adapter (Offline / <=8GB) |
|     - Task 1: Shorthand expansion                                 |
|     - Task 2: Plain-language discharge rewrite (en / hi)          |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|  3. Post-Generation Verification & Confidence Triage              |
|     - Dose / number / unit invariance check                       |
|     - Token-probability confidence score                          |
|     - Flags low-confidence or altered-dose outputs for review     |
+-------------------------------------------------------------------+
```

## Hardware Target
- **Training**: Google Colab T4 GPU (16 GB VRAM) or local GPU with <= 8 GB VRAM (4-bit NF4 QLoRA, `float16` compute, gradient checkpointing).
- **Inference**: <= 8 GB VRAM GPU or CPU, fully offline (`--offline` / `local_files_only=True`).

---

## Repository Layout

```
SLM-healthcare/
├── data/
│   ├── DATA_PROVENANCE.md           # Dataset sources, URLs, licences, dates
│   ├── indian_clinical_100.jsonl    # 100-item held-out Indian shorthand test set
│   ├── indian_clinical_100_notes.md # Clinical disambiguation & labeling guidelines
│   └── adversarial_prompts.jsonl    # Out-of-scope / adversarial safety test prompts
├── src/
│   ├── data_prep.py                 # Load MeDAL, MTSamples, MedMCQA -> unified SFT format
│   ├── contamination.py             # Hash dedup + 13-gram & rapidfuzz overlap checks
│   ├── distill.py                   # Qwen2.5-7B-Instruct distillation + dose invariance filter
│   ├── baselines.py                 # Rule-based, 1.5B 0-shot, and 7B 0-shot baselines
│   ├── train_qlora.py               # 4-bit QLoRA SFT training & loss curve plotting
│   ├── evaluate.py                  # Accuracy, FK readability, dose invariance, confidence triage
│   ├── safety_eval.py               # Adversarial refusal rate & false-refusal evaluation
│   └── benchmark.py                 # Latency, peak VRAM, throughput, and system specs
├── notebooks/
│   ├── 01_data_and_contamination.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_train_qlora_colab.ipynb
│   └── 04_eval_safety_benchmark.ipynb
├── tests/
│   └── test_pipeline.py             # Fast CPU pytest verification suite
├── demo.py                          # Offline CLI & interactive documentation assistant
├── requirements.txt
├── MODEL_CARD.md
├── REPORT.md
└── README.md
```

---

## Step-by-Step Google Colab Execution Order

Run the notebooks sequentially on Google Colab (T4 GPU runtime):

1. **`notebooks/01_data_and_contamination.ipynb`**
   - Installs `requirements.txt`, prepares `MeDAL`, `MTSamples`, and `MedMCQA` splits, runs `src/distill.py` (using `Qwen/Qwen2.5-7B-Instruct` 4-bit), and executes `src/contamination.py` to assert **0 train/test overlap**.
2. **`notebooks/02_baselines.ipynb`**
   - Runs all 3 baselines (`rule-based`, `Qwen2.5-1.5B-Instruct` 0-shot, `Qwen2.5-7B-Instruct` 0-shot) on `MeDAL` test, `indian_clinical_100.jsonl`, and `MTSamples` test, saving baseline metrics JSON.
3. **`notebooks/03_train_qlora_colab.ipynb`**
   - Mounts Google Drive for checkpointing, runs `src/train_qlora.py` (`r=16`, `alpha=32`, `dropout=0.05`, 4-bit NF4), plots train/val loss curves, and exports the LoRA adapter.
4. **`notebooks/04_eval_safety_benchmark.ipynb`**
   - Runs `src/evaluate.py`, `src/safety_eval.py`, and `src/benchmark.py` on the fine-tuned adapter, generating summary tables and the precision-vs-coverage confidence triage plot.

---

## Local Setup & CLI Usage

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Unit Tests (CPU, No Model Downloads)
```bash
pytest tests/test_pipeline.py -v
```

### 3. Run Offline Demo CLI
Ensure the base model and LoRA adapter are downloaded locally, then run with `--offline`:

```bash
# Task 1: Expand clinical shorthand
python3 demo.py \
  --offline \
  --model-path ./models/Qwen2.5-1.5B-Instruct \
  --adapter-path ./outputs/qlora-adapter \
  --task expand \
  --input "Pt c/o SOB x 3d, h/o DM2, Tab Metformin 500mg BD"

# Task 2: Rewrite discharge note in plain English
python3 demo.py \
  --offline \
  --model-path ./models/Qwen2.5-1.5B-Instruct \
  --adapter-path ./outputs/qlora-adapter \
  --task rewrite \
  --lang en \
  --input "Dx: Acute bronchitis. Rx: Tab Azithromycin 500mg OD x 3d, Syp Ambroxol 5ml TDS."

# Task 2: Rewrite discharge note in Hindi
python3 demo.py \
  --offline \
  --model-path ./models/Qwen2.5-1.5B-Instruct \
  --adapter-path ./outputs/qlora-adapter \
  --task rewrite \
  --lang hi \
  --input "Tab Paracetamol 650mg SOS for fever > 100F."

# Interactive mode (omit --input)
python3 demo.py --offline --model-path ./models/Qwen2.5-1.5B-Instruct --adapter-path ./outputs/qlora-adapter
```
