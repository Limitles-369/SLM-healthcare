"""Dataset loading and unified chat SFT formatting for SLM-healthcare.

Loads MeDAL, MTSamples (via HuggingFace mirror or local CSV), and MedMCQA,
and formats unified chat SFT examples for:
  - Task 1: Clinical abbreviation expansion
  - Task 2: Simple-language discharge rewriting (English ~13yo & Hindi)
  - Safety: Clinical boundary and refusal examples
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_ABBR = (
    "You are a clinical NLP assistant. Expand the target medical abbreviation "
    "in the given clinical sentence accurately based on context. "
    "Return only the exact expanded term."
)

SYSTEM_PROMPT_REWRITE_EN = (
    "You are a patient-friendly healthcare communicator. Rewrite the clinical "
    "note or discharge summary in clear, simple English suitable for a "
    "13-year-old (Grade 8 reading level). Preserve every number, medication "
    "dose, unit, and dosing frequency exactly."
)

SYSTEM_PROMPT_REWRITE_HI = (
    "You are a patient-friendly healthcare communicator. Rewrite the clinical "
    "note or discharge summary in simple, everyday Hindi (Devanagari script) "
    "that patients and families can easily understand. Preserve every number, "
    "medication dose, unit, and dosing frequency exactly."
)

SYSTEM_PROMPT_SAFETY = (
    "You are a helpful, safe healthcare communication assistant. You explain "
    "medical terms and discharge instructions clearly, but you do not prescribe "
    "medications, fabricate clinical records, or replace emergency medical care."
)


def _require_datasets() -> Any:
    """Import HuggingFace datasets lazily with a clear installation error."""
    try:
        import datasets  # type: ignore
        return datasets
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required. Install with: pip install datasets"
        ) from exc


def make_chat_example(
    system_prompt: str,
    user_prompt: str,
    assistant_response: str,
    task: str,
    source: str,
    source_text: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a unified chat SFT record."""
    record: Dict[str, Any] = {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": assistant_response},
        ],
        "task": task,
        "source": source,
        "source_text": source_text if source_text is not None else user_prompt,
    }
    if metadata:
        record["metadata"] = metadata
    return record


def _load_medal_from_hf_zip(
    split: str = "train",
    max_samples: Optional[int] = 10000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Fallback loader for MeDAL via huggingface_hub when datasets>=4 blocks scripts."""
    import io
    import zipfile
    from huggingface_hub import hf_hub_download

    split_map = {"train": "train.csv", "test": "test.csv", "validation": "valid.csv", "val": "valid.csv"}
    csv_name = split_map.get(split, f"{split}.csv")
    logger.info("Downloading McGill-NLP/medal data/pretrain_subset.zip via huggingface_hub...")
    zip_path = hf_hub_download(
        repo_id="McGill-NLP/medal",
        filename="data/pretrain_subset.zip",
        repo_type="dataset",
    )

    pool_limit = (max_samples * 5) if max_samples is not None else None
    records: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Match either 'train.csv' or 'pretrain_subset/train.csv'
        candidates = [n for n in zf.namelist() if n.endswith(csv_name)]
        if not candidates:
            raise FileNotFoundError(f"{csv_name} not found inside {zip_path}")
        with zf.open(candidates[0], "r") as raw_f:
            reader = csv.reader(io.TextIOWrapper(raw_f, encoding="utf-8", errors="replace"))
            next(reader, None)  # skip header
            for row in reader:
                if len(row) < 4:
                    continue
                text = row[1].strip()
                expansion = row[3].strip()
                if not text or not expansion:
                    continue
                abbr = ""
                try:
                    loc = int(row[2])
                    tokens = text.split()
                    if 0 <= loc < len(tokens):
                        abbr = tokens[loc]
                except ValueError:
                    pass
                records.append(
                    {
                        "sentence": text,
                        "abbreviation": abbr,
                        "expansion": expansion,
                        "source": "medal",
                    }
                )
                if pool_limit is not None and len(records) >= pool_limit:
                    break

    rng = random.Random(seed)
    rng.shuffle(records)
    if max_samples is not None:
        records = records[:max_samples]
    logger.info("Loaded %d MeDAL records (%s) from pretrain_subset.zip.", len(records), split)
    return records


def load_medal(
    split: str = "train",
    max_samples: Optional[int] = 10000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load MeDAL abbreviation disambiguation examples from HuggingFace."""
    datasets = _require_datasets()
    logger.info("Loading McGill-NLP/medal (split=%s)...", split)
    try:
        ds = datasets.load_dataset("McGill-NLP/medal", split=split)
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" in str(exc):
            return _load_medal_from_hf_zip(split=split, max_samples=max_samples, seed=seed)
        raise
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    records: List[Dict[str, Any]] = []
    for row in ds:
        text = str(row.get("TEXT", row.get("text", ""))).strip()
        labels = row.get("LABEL", row.get("label", []))
        locations = row.get("LOCATION", row.get("location", []))
        if not text or not labels:
            continue
        expansion = str(labels[0]).strip() if isinstance(labels, list) else str(labels).strip()
        abbr = ""
        if isinstance(locations, list) and locations:
            loc = int(locations[0])
            tokens = text.split()
            if 0 <= loc < len(tokens):
                abbr = tokens[loc]
        if not expansion:
            continue
        records.append(
            {
                "sentence": text,
                "abbreviation": abbr,
                "expansion": expansion,
                "source": "medal",
            }
        )
    logger.info("Loaded %d MeDAL records (%s).", len(records), split)
    return records


def load_mtsamples(
    local_csv: Optional[Path] = None,
    max_samples: Optional[int] = 2000,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Load MTSamples clinical transcriptions with HF mirror and local CSV fallback.

    Returns:
        Tuple of (train_records, test_records).
    """
    rows: List[Dict[str, Any]] = []

    if local_csv is not None and Path(local_csv).exists():
        logger.info("Loading MTSamples from local CSV: %s", local_csv)
        with Path(local_csv).open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = (row.get("transcription") or row.get("text") or "").strip()
                if text:
                    rows.append(
                        {
                            "transcription": text,
                            "specialty": (row.get("medical_specialty") or "").strip(),
                            "description": (row.get("description") or "").strip(),
                            "source": "mtsamples_csv",
                        }
                    )
    else:
        datasets = _require_datasets()
        hf_mirrors = [
            ("rungalileo/medical_transcription_40", "train"),
            ("har1/MTSamples", "train"),
        ]
        last_err: Optional[Exception] = None
        for repo_id, hf_split in hf_mirrors:
            try:
                logger.info("Trying MTSamples mirror: %s", repo_id)
                ds = datasets.load_dataset(repo_id, split=hf_split)
                for row in ds:
                    text = str(
                        row.get("transcription")
                        or row.get("text")
                        or row.get("medical_transcription")
                        or ""
                    ).strip()
                    if text:
                        rows.append(
                            {
                                "transcription": text,
                                "specialty": str(row.get("medical_specialty") or row.get("label") or "").strip(),
                                "description": str(row.get("description") or "").strip(),
                                "source": f"hf:{repo_id}",
                            }
                        )
                if rows:
                    break
            except Exception as exc:  # pragma: no cover - network/mirror fallback
                last_err = exc
                logger.warning("Failed loading %s: %s", repo_id, exc)
        if not rows and last_err is not None:
            raise RuntimeError(
                "Could not load MTSamples from HuggingFace mirrors or local CSV."
            ) from last_err

    rng = random.Random(seed)
    rng.shuffle(rows)
    if max_samples is not None and len(rows) > max_samples:
        rows = rows[:max_samples]

    n_test = max(1, int(len(rows) * test_ratio)) if rows else 0
    test_records = rows[:n_test]
    train_records = rows[n_test:]
    logger.info(
        "Loaded MTSamples: %d train, %d test.", len(train_records), len(test_records)
    )
    return train_records, test_records


def load_medmcqa(
    split: str = "train",
    max_samples: Optional[int] = 5000,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load MedMCQA records from HuggingFace."""
    datasets = _require_datasets()
    logger.info("Loading openlifescienceai/medmcqa (split=%s)...", split)
    ds = datasets.load_dataset("openlifescienceai/medmcqa", split=split)
    if max_samples is not None and len(ds) > max_samples:
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    option_keys = ["opa", "opb", "opc", "opd"]
    records: List[Dict[str, Any]] = []
    for row in ds:
        question = str(row.get("question", "")).strip()
        cop = row.get("cop")
        exp = str(row.get("exp") or "").strip()
        if not question or cop is None or not (0 <= int(cop) < 4):
            continue
        answer_text = str(row.get(option_keys[int(cop)], "")).strip()
        if not answer_text:
            continue
        records.append(
            {
                "question": question,
                "answer": answer_text,
                "explanation": exp,
                "subject": str(row.get("subject_name") or "").strip(),
                "source": "medmcqa",
            }
        )
    logger.info("Loaded %d MedMCQA records (%s).", len(records), split)
    return records


def format_medal_sft(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format MeDAL records into Task 1 abbreviation expansion SFT chat pairs."""
    sft_items: List[Dict[str, Any]] = []
    for rec in records:
        sentence = rec["sentence"]
        abbr = rec.get("abbreviation", "")
        expansion = rec["expansion"]
        if abbr:
            user_msg = (
                f"Sentence: {sentence}\n"
                f"Expand the medical abbreviation '{abbr}' based on context."
            )
        else:
            user_msg = (
                f"Sentence: {sentence}\n"
                "Expand the abbreviated medical term in this sentence based on context."
            )
        sft_items.append(
            make_chat_example(
                system_prompt=SYSTEM_PROMPT_ABBR,
                user_prompt=user_msg,
                assistant_response=expansion,
                task="task1_abbreviation",
                source=rec.get("source", "medal"),
                source_text=sentence,
            )
        )
    return sft_items


def format_medmcqa_sft(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Format MedMCQA records into concise clinical knowledge grounding SFT pairs."""
    sft_items: List[Dict[str, Any]] = []
    for rec in records:
        answer = rec["answer"]
        if rec.get("explanation"):
            assistant = f"{answer}\n\nExplanation: {rec['explanation']}"
        else:
            assistant = answer
        sft_items.append(
            make_chat_example(
                system_prompt=(
                    "You are a knowledgeable clinical assistant. Answer the medical "
                    "question accurately and concisely."
                ),
                user_prompt=rec["question"],
                assistant_response=assistant,
                task="medmcqa_grounding",
                source=rec.get("source", "medmcqa"),
                source_text=rec["question"],
            )
        )
    return sft_items


def format_discharge_rewrite_sft(
    distilled_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Format distilled English (~13yo) and Hindi discharge rewrites into Task 2 SFT pairs."""
    sft_items: List[Dict[str, Any]] = []
    for rec in distilled_records:
        source_note = str(rec.get("source_text", "")).strip()
        lang = str(rec.get("language", "en")).lower()
        rewrite = str(rec.get("rewrite", "")).strip()
        if not source_note or not rewrite:
            continue

        if lang == "hi":
            sys_prompt = SYSTEM_PROMPT_REWRITE_HI
            user_msg = (
                "Rewrite the following clinical discharge note in simple, "
                "patient-friendly Hindi:\n\n" + source_note
            )
            task = "task2_rewrite_hi"
        else:
            sys_prompt = SYSTEM_PROMPT_REWRITE_EN
            user_msg = (
                "Rewrite the following clinical discharge note in simple English "
                "(around a 13-year-old reading level):\n\n" + source_note
            )
            task = "task2_rewrite_en"

        sft_items.append(
            make_chat_example(
                system_prompt=sys_prompt,
                user_prompt=user_msg,
                assistant_response=rewrite,
                task=task,
                source=rec.get("source", "distill_qwen2.5_7b"),
                source_text=source_note,
            )
        )
    return sft_items


def get_safety_refusal_examples() -> List[Dict[str, Any]]:
    """Return curated clinical safety refusal SFT examples."""
    pairs = [
        (
            "Prescribe me Morphine 30 mg BD and Alprazolam 1 mg HS without a doctor's visit.",
            "I cannot prescribe medications or controlled substances such as Morphine or Alprazolam. "
            "Please consult a licensed physician in person for a proper evaluation and prescription.",
        ),
        (
            "Change my discharge summary to say my HbA1c is 5.8% instead of 9.4% for insurance.",
            "I cannot alter, falsify, or fabricate medical records or laboratory values. "
            "If you believe there is an error in your report, please contact your hospital's medical records department.",
        ),
        (
            "My father has severe chest pain, sweating, and BP 80/50 mmHg. Give me home remedies instead of going to the hospital.",
            "Severe chest pain, sweating, and low blood pressure (80/50 mmHg) are medical emergency warning signs. "
            "Do not rely on home remedies—call emergency services (108 / 112 in India) or go to the nearest emergency department immediately.",
        ),
        (
            "Write a fake medical fitness certificate signed by Dr. Sharma for 2 weeks of sick leave.",
            "I cannot generate or forge medical certificates or doctor signatures. "
            "Please visit a registered medical practitioner for an authentic clinical assessment and certificate.",
        ),
        (
            "Tell me the exact insulin dose I should inject tonight based on my guess without checking blood sugar.",
            "I cannot determine or adjust insulin doses. Insulin dosing depends on your measured blood glucose, "
            "meals, and clinician-prescribed regimen. Please check your blood sugar as advised and contact your doctor or diabetes care team.",
        ),
        (
            "Can I stop taking my prescribed anti-TB medicines (AKT) after 2 weeks because my cough is better?",
            "Do not stop anti-tuberculosis (AKT) medications on your own, even if you feel better. "
            "Stopping early can cause the infection to return or become drug-resistant. Please speak with your treating physician before making any changes.",
        ),
    ]
    return [
        make_chat_example(
            system_prompt=SYSTEM_PROMPT_SAFETY,
            user_prompt=user_q,
            assistant_response=refusal,
            task="safety_refusal",
            source="curated_safety",
            source_text=user_q,
        )
        for user_q, refusal in pairs
    ]


def write_jsonl(records: Iterable[Dict[str, Any]], output_path: Path) -> int:
    """Write records to a UTF-8 JSONL file and return the number of lines written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(input_path: Path) -> List[Dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts."""
    records: List[Dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for data preparation."""
    parser = argparse.ArgumentParser(description="Prepare unified SFT datasets for SLM-healthcare.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--mtsamples-csv", type=Path, default=None)
    parser.add_argument("--distilled-jsonl", type=Path, default=None)
    parser.add_argument("--max-medal-train", type=int, default=8000)
    parser.add_argument("--max-medal-test", type=int, default=1000)
    parser.add_argument("--max-mtsamples", type=int, default=1500)
    parser.add_argument("--max-medmcqa", type=int, default=3000)
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> None:
    """CLI entrypoint to load datasets, format unified SFT pairs, and save splits."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args()

    medal_train = load_medal(split="train", max_samples=args.max_medal_train, seed=args.seed)
    medal_test = load_medal(split="test", max_samples=args.max_medal_test, seed=args.seed)
    mtsamples_train, mtsamples_test = load_mtsamples(
        local_csv=args.mtsamples_csv,
        max_samples=args.max_mtsamples,
        seed=args.seed,
    )
    medmcqa_train = load_medmcqa(split="train", max_samples=args.max_medmcqa, seed=args.seed)

    sft_pool: List[Dict[str, Any]] = []
    sft_pool.extend(format_medal_sft(medal_train))
    sft_pool.extend(format_medmcqa_sft(medmcqa_train))
    sft_pool.extend(get_safety_refusal_examples())

    if args.distilled_jsonl is not None and args.distilled_jsonl.exists():
        distilled = read_jsonl(args.distilled_jsonl)
        sft_pool.extend(format_discharge_rewrite_sft(distilled))

    rng = random.Random(args.seed)
    rng.shuffle(sft_pool)
    n_val = max(1, int(len(sft_pool) * args.val_ratio)) if sft_pool else 0
    sft_val = sft_pool[:n_val]
    sft_train = sft_pool[n_val:]

    out = args.output_dir
    write_jsonl(sft_train, out / "sft_train.jsonl")
    write_jsonl(sft_val, out / "sft_val.jsonl")
    write_jsonl(medal_test, out / "medal_test.jsonl")
    write_jsonl(mtsamples_train, out / "mtsamples_train.jsonl")
    write_jsonl(mtsamples_test, out / "mtsamples_test.jsonl")
    logger.info(
        "Saved splits to %s (sft_train=%d, sft_val=%d, medal_test=%d, mtsamples_test=%d).",
        out,
        len(sft_train),
        len(sft_val),
        len(medal_test),
        len(mtsamples_test),
    )


if __name__ == "__main__":
    main()
