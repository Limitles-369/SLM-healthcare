# Data Provenance & Licensing Log

This document tracks all datasets, teacher models, and custom evaluation sets used in **SLM-healthcare**.

## 1. Datasets & Sources

| Name | Role | Source URL | Download Date | License / Terms | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MeDAL** | Task 1: Clinical abbreviation disambiguation (train / val / test) | https://huggingface.co/datasets/McGill-NLP/medal | `YYYY-MM-DD` *(populated at run time)* | MIT / Academic Research (PubMed abstracts) | Large-scale medical abbreviation disambiguation dataset derived from PubMed abstracts. |
| **MTSamples** | Task 2: Clinical notes / discharge summaries for English & Hindi simplification | https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions (HF mirror fallback supported in `src/data_prep.py`) | `YYYY-MM-DD` *(populated at run time)* | CC0 / Public Domain educational transcriptions | De-identified sample medical transcriptions across specialties; split into train/test with contamination filtering. |
| **MedMCQA** | Auxiliary Indian medical QA / terminology grounding | https://huggingface.co/datasets/openlifescienceai/medmcqa | `YYYY-MM-DD` *(populated at run time)* | MIT / Apache-2.0 | Indian medical entrance exam (AIIMS / NEET PG) multiple-choice dataset; used for Indian clinical context & terminology. |
| **Qwen2.5-7B-Instruct** | Teacher model for open-weight Task 2 distillation | https://huggingface.co/Qwen/Qwen2.5-7B-Instruct | `YYYY-MM-DD` *(populated at run time)* | Apache-2.0 | Loaded in 4-bit NF4 quantization via `bitsandbytes` in `src/distill.py` with strict numeric/dose/unit/frequency post-filtering. |
| **Indian Clinical 100** | Task 1: Held-out Indian clinical shorthand evaluation set (`data/indian_clinical_100.jsonl`) | Project-authored (`data/indian_clinical_100.jsonl`) | `2026-12-03` | MIT / CC-BY-4.0 | 100 synthetic, de-identified Indian OPD/IPD shorthand sentences with ambiguous context pairs. Never included in training. |

## 2. Contamination & Deduplication Policy

All training splits are checked against all held-out test splits (`MeDAL test`, `indian_clinical_100.jsonl`, `MTSamples test`) using `src/contamination.py`:
1. **Exact Hash Deduplication**: Normalized text SHA-256 deduplication within and across splits.
2. **13-gram Overlap Check**: Any training example sharing a 13-word shingle with any test example is removed.
3. **Fuzzy Similarity Check**: Any training example with `rapidfuzz` token-set similarity $\ge 85\%$ against any test example is removed.

## 3. Run Log

| Run Timestamp | Script | Split Counts (Before -> After Clean) | Overlap Removed | Notes |
| :--- | :--- | :--- | :--- | :--- |
| *(pending)* | `src/data_prep.py` | - | - | - |
| *(pending)* | `src/distill.py` | - | - | - |
| *(pending)* | `src/contamination.py` | - | - | - |
