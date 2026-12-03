# Indian Clinical 100 (`indian_clinical_100.jsonl`) — Labeling Guidelines & Notes

## 1. Purpose
`data/indian_clinical_100.jsonl` is a 100-item held-out evaluation benchmark designed to test clinical abbreviation expansion in **Indian outpatient (OPD), inpatient (IPD), and discharge summary** contexts. Standard Western datasets (such as MeDAL) under-represent Indian prescription and ward shorthand (e.g., `OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `c/o`, `h/o`, `r/v`, `T.`, `Inj.`, `Syp.`, `FBS`, `PPBS`, `KFT`, `LFT`).

All 100 items are **100% synthetic and de-identified**—no real patient names, dates of birth, hospital registration numbers, or identifiable clinical records are used.

## 2. Schema
Each line in `data/indian_clinical_100.jsonl` is a valid JSON object with the following keys:
- `id` (`int`): Unique sequential identifier `1..100`.
- `sentence` (`str`): Realistic Indian clinical note or prescription line containing the target abbreviation.
- `abbreviation` (`str`): The exact target shorthand token in `sentence`.
- `candidates` (`list[str]`): Two or more plausible clinical expansions for `abbreviation`.
- `expansion` (`str`): The single ground-truth expansion, guaranteed to be an exact member of `candidates`.
- `category` (`str`): Primary clinical category:
  - `dosing` — frequency and timing shorthand (`OD`, `BD`, `TDS`, `QID`, `HS`, `SOS`, `PRN`, `stat`, `AC`, `PC`)
  - `route` — formulation and route of administration (`T.`, `Tab.`, `Cap.`, `Inj.`, `Syp.`, `IV`, `IM`, `SC`, `PO`, `SL`, `PR`)
  - `history` — OPD/IPD history and follow-up (`c/o`, `h/o`, `k/c/o`, `r/v`, `f/u`, `s/p`, `NAD`, `NKDA`)
  - `investigation` — lab and diagnostic panels (`FBS`, `PPBS`, `RBS`, `CBC`, `LFT`, `KFT`, `RFT`, `PT`, `INR`, `USG`, `ECG`, `CXR`, `ABG`, `HbA1c`)
  - `vitals` — bedside measurements (`BP`, `PR`, `RR`, `SpO2`, `Temp`, `GRBS`)
  - `diagnosis` — common Indian OPD/IPD conditions (`DM2`, `HTN`, `SOB`, `CAD`, `CKD`, `COPD`, `UTI`, `URTI`, `AGE`, `DVT`)
  - `ambiguous` — context-dependent abbreviations paired across contrasting sentences

## 3. Ambiguous Context Pairs
To prevent models from relying on unigram frequency priors, the dataset includes **explicit ambiguous context pairs** where the same abbreviation has different ground-truth expansions depending on surrounding clinical cues:

| Abbreviation | Context A Expansion | Context B Expansion |
| :--- | :--- | :--- |
| `OD` | once daily (oral dosing) | right eye (oculus dexter, ophthalmology) / overdose (toxicology) |
| `PT` | prothrombin time (coagulation lab) | physiotherapy (rehabilitation) / patient (ward note) |
| `PR` | pulse rate (vitals) | per rectum (examination / route) |
| `BP` | blood pressure (vitals) | bipolar disorder (psychiatry) |
| `MS` | mitral stenosis (cardiology) | multiple sclerosis (neurology) / musculoskeletal (orthopedics) |
| `RA` | rheumatoid arthritis (rheumatology) | room air (oxygenation / SpO2) |
| `TB` | tuberculosis (infectious disease) | total bilirubin (liver panel) |
| `CA` | carcinoma (oncology) | calcium (electrolytes) |
| `PE` | pulmonary embolism (pulmonology) | pleural effusion (chest imaging) |
| `DM` | diabetes mellitus (endocrinology) | diastolic murmur (cardiac auscultation) |
| `AF` | atrial fibrillation (ECG/cardiology) | amniotic fluid (obstetrics) |
| `MI` | myocardial infarction (cardiology) | mitral incompetence (echocardiography) |
| `HR` | heart rate (vitals) | hour (timing) |
| `CCF` | congestive cardiac failure (cardiology) | carotid-cavernous fistula (neuro-ophthalmology) |

## 4. Disambiguation & Quality Rules
1. Every `expansion` must appear verbatim in `candidates`.
2. Distractor candidates must be medically plausible expansions of the same abbreviation (not random words).
3. Sentences reflect authentic Indian clinical phrasing (e.g., `T. Metformin 500mg BD`, `c/o SOB x 3 days`, `k/c/o DM2 & HTN`, `r/v after 5 days with FBS, PPBS`).
4. No item from `data/indian_clinical_100.jsonl` may be used for training or prompt few-shot examples; `src/contamination.py` enforces zero overlap against all training splits.
