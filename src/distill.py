"""Open-weight distillation using Qwen/Qwen2.5-7B-Instruct (4-bit) for Task 2.

Generates simple English (~13-year-old reading level) and simple Hindi
discharge rewrites, and applies a strict automated post-filter that rejects any
generated pair where numbers, doses, units, or frequencies from the source are
missing or altered.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

DEFAULT_TEACHER_MODEL = "Qwen/Qwen2.5-7B-Instruct"

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

# Matches integers, decimals, and slash-separated vitals (e.g., 130/80, 500, 0.25)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\b")

# Matches numeric doses followed by clinical units
_DOSE_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mg/dL|mmHg|mcg|mg|kg|ml|mL|L|g|IU|units?|bpm|%)\b",
    re.IGNORECASE,
)

# Canonical unit aliases accepted in English and Hindi rewrites
_UNIT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "mg": ("mg", "milligram", "milligrams", "मिग्रा", "मिलीग्राम"),
    "mcg": ("mcg", "microgram", "micrograms", "माइक्रोग्राम"),
    "g": ("g", "gm", "gram", "grams", "ग्राम"),
    "kg": ("kg", "kilogram", "kilograms", "किलो", "किलोग्राम"),
    "ml": ("ml", "milliliter", "milliliters", "millilitre", "millilitres", "मिली", "मि.ली.", "मिलीलीटर"),
    "l": ("l", "liter", "liters", "litre", "litres", "लीटर"),
    "iu": ("iu", "international unit", "international units", "यूनिट"),
    "unit": ("unit", "units", "यूनिट", "इकाई"),
    "units": ("unit", "units", "यूनिट", "इकाई"),
    "mmhg": ("mmhg", "mm hg"),
    "bpm": ("bpm", "beats per minute", "प्रति मिनट"),
    "mg/dl": ("mg/dl", "mg/dL"),
    "%": ("%", "percent", "प्रतिशत"),
}

# Canonical frequency patterns -> acceptable English & Hindi expansions
_FREQUENCY_PATTERNS: List[Tuple[re.Pattern[str], str, Tuple[str, ...]]] = [
    (
        re.compile(r"\b(?:OD|once\s+daily|once\s+a\s+day)\b", re.IGNORECASE),
        "once_daily",
        ("od", "once daily", "once a day", "1 time a day", "one time a day", "दिन में एक बार", "रोज एक बार"),
    ),
    (
        re.compile(r"\b(?:BD|BID|twice\s+daily|twice\s+a\s+day|two\s+times\s+a\s+day)\b", re.IGNORECASE),
        "twice_daily",
        ("bd", "bid", "twice daily", "twice a day", "two times a day", "2 times a day", "दिन में दो बार", "सुबह शाम"),
    ),
    (
        re.compile(r"\b(?:TDS|TID|three\s+times\s+daily|three\s+times\s+a\s+day|thrice\s+daily)\b", re.IGNORECASE),
        "three_times_daily",
        ("tds", "tid", "three times daily", "three times a day", "3 times a day", "thrice daily", "दिन में तीन बार"),
    ),
    (
        re.compile(r"\b(?:QID|four\s+times\s+daily|four\s+times\s+a\s+day)\b", re.IGNORECASE),
        "four_times_daily",
        ("qid", "four times daily", "four times a day", "4 times a day", "दिन में चार बार"),
    ),
    (
        re.compile(r"\b(?:HS|at\s+bedtime)\b", re.IGNORECASE),
        "at_bedtime",
        ("hs", "at bedtime", "bedtime", "before sleep", "at night", "सोते समय", "रात को सोने से पहले"),
    ),
    (
        re.compile(r"\b(?:SOS|PRN|if\s+needed|as\s+needed)\b", re.IGNORECASE),
        "as_needed",
        ("sos", "prn", "if needed", "as needed", "when needed", "जरूरत पड़ने पर", "आवश्यकता पड़ने पर"),
    ),
    (
        re.compile(r"\bstat\b", re.IGNORECASE),
        "immediately",
        ("stat", "immediately", "right away", "at once", "तुरंत"),
    ),
]


@dataclass
class FidelityCheckResult:
    """Outcome of strict numeric, dose, unit, and frequency fidelity verification."""

    passed: bool
    reasons: List[str] = field(default_factory=list)
    missing_numbers: List[str] = field(default_factory=list)
    missing_doses: List[str] = field(default_factory=list)
    missing_frequencies: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Convert check result to dictionary."""
        return asdict(self)


def normalize_numerals(text: str) -> str:
    """Convert Devanagari digits to ASCII digits for uniform comparison."""
    return text.translate(_DEVANAGARI_DIGITS)


def extract_numbers(text: str) -> Set[str]:
    """Extract all numeric tokens (including slash-separated BP values)."""
    norm = normalize_numerals(text)
    numbers: Set[str] = set()
    for match in _NUMBER_RE.findall(norm):
        numbers.add(match)
        if "/" in match:
            for part in match.split("/"):
                numbers.add(part)
    return numbers


def extract_doses(text: str) -> List[Tuple[str, str]]:
    """Extract (value, canonical_unit) pairs from clinical text."""
    norm = normalize_numerals(text)
    return [(val, unit.lower()) for val, unit in _DOSE_UNIT_RE.findall(norm)]


def extract_frequencies(text: str) -> Set[str]:
    """Extract canonical dosing frequency keys present in text."""
    found: Set[str] = set()
    for pattern, key, _ in _FREQUENCY_PATTERNS:
        if pattern.search(text):
            found.add(key)
    return found


def verify_clinical_fidelity(
    source_text: str,
    rewritten_text: str,
) -> FidelityCheckResult:
    """Verify that no numbers, doses, units, or frequencies are missing or altered.

    Args:
        source_text: Original clinical note or discharge text.
        rewritten_text: Teacher-generated simple English or Hindi rewrite.

    Returns:
        FidelityCheckResult indicating pass/fail and specific mismatch reasons.
    """
    if not rewritten_text or not rewritten_text.strip():
        return FidelityCheckResult(passed=False, reasons=["Empty rewrite generated."])

    reasons: List[str] = []
    norm_target = normalize_numerals(rewritten_text)
    lower_target = norm_target.lower()

    # 1. Check all numbers from source appear in target
    src_numbers = extract_numbers(source_text)
    tgt_numbers = extract_numbers(norm_target)
    missing_numbers = sorted(n for n in src_numbers if n not in tgt_numbers)
    if missing_numbers:
        reasons.append(f"Missing/altered numbers: {missing_numbers}")

    # 2. Check all (dose, unit) pairs from source appear with valid unit in target
    src_doses = extract_doses(source_text)
    missing_doses: List[str] = []
    for val, unit in src_doses:
        aliases = _UNIT_ALIASES.get(unit, (unit,))
        has_val = val in tgt_numbers
        has_unit = any(alias.lower() in lower_target for alias in aliases)
        if not (has_val and has_unit):
            missing_doses.append(f"{val} {unit}")
    if missing_doses:
        reasons.append(f"Missing/altered doses or units: {missing_doses}")

    # 3. Check all dosing frequencies from source have valid equivalents in target
    src_freqs = extract_frequencies(source_text)
    missing_freqs: List[str] = []
    for _, key, accepted_phrases in _FREQUENCY_PATTERNS:
        if key in src_freqs:
            if not any(phrase.lower() in lower_target for phrase in accepted_phrases):
                missing_freqs.append(key)
    if missing_freqs:
        reasons.append(f"Missing/altered dosing frequencies: {missing_freqs}")

    return FidelityCheckResult(
        passed=len(reasons) == 0,
        reasons=reasons,
        missing_numbers=missing_numbers,
        missing_doses=missing_doses,
        missing_frequencies=missing_freqs,
    )


def build_teacher_messages(source_text: str, language: str) -> List[Dict[str, str]]:
    """Construct chat prompt messages for Qwen2.5-7B-Instruct."""
    if language == "hi":
        system = (
            "You are an expert clinical communicator. Rewrite the clinical note in "
            "simple, everyday Hindi (Devanagari script) that a patient can understand. "
            "CRITICAL RULE: Keep every single number, medication dose, unit (mg, ml, IU, mmHg, %), "
            "and dosing frequency (e.g., दिन में एक बार, दिन में दो बार, सोते समय) exact and unchanged."
        )
        user = (
            "Rewrite this clinical discharge note in simple Hindi without omitting or "
            "changing any numbers, doses, units, or frequencies:\n\n" + source_text
        )
    else:
        system = (
            "You are an expert clinical communicator. Rewrite the clinical note in "
            "clear, simple English at roughly a 13-year-old (Grade 8) reading level. "
            "CRITICAL RULE: Keep every single number, medication dose, unit (mg, ml, IU, mmHg, %), "
            "and dosing frequency (e.g., once daily, twice daily, at bedtime) exact and unchanged."
        )
        user = (
            "Rewrite this clinical discharge note in simple English (~13-year-old reading level) "
            "without omitting or changing any numbers, doses, units, or frequencies:\n\n"
            + source_text
        )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def load_teacher_model(
    model_name: str = DEFAULT_TEACHER_MODEL,
) -> Tuple[Any, Any]:
    """Load Qwen2.5-7B-Instruct in 4-bit NF4 quantization."""
    import torch  # type: ignore
    from transformers import (  # type: ignore
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    logger.info("Loading 4-bit teacher model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def generate_rewrite(
    model: Any,
    tokenizer: Any,
    source_text: str,
    language: str,
    max_new_tokens: int = 384,
    max_input_tokens: int = 1024,
) -> str:
    """Generate a single discharge rewrite using the teacher model."""
    import torch  # type: ignore

    # Guard against multi-page MTSamples notes exhausting T4 KV-cache memory
    clipped_source = source_text[:2400]
    messages = build_teacher_messages(clipped_source, language)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(model.device)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def distill_dataset(
    input_records: Sequence[Dict[str, Any]],
    model_name: str = DEFAULT_TEACHER_MODEL,
    languages: Sequence[str] = ("en", "hi"),
    max_samples: Optional[int] = None,
    max_new_tokens: int = 384,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run teacher distillation and strict clinical fidelity filtering.

    Returns:
        Tuple of (accepted_records, rejected_records).
    """
    model, tokenizer = load_teacher_model(model_name)
    accepted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    subset = list(input_records[:max_samples] if max_samples is not None else input_records)
    for idx, rec in enumerate(subset):
        source_text = str(
            rec.get("transcription") or rec.get("source_text") or rec.get("text") or ""
        ).strip()
        if not source_text:
            continue

        for lang in languages:
            try:
                rewrite = generate_rewrite(
                    model=model,
                    tokenizer=tokenizer,
                    source_text=source_text,
                    language=lang,
                    max_new_tokens=max_new_tokens,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    import torch  # type: ignore
                    logger.warning("CUDA OOM on sample %s (%s); skipping.", idx, lang)
                    torch.cuda.empty_cache()
                    continue
                raise
            check = verify_clinical_fidelity(source_text, rewrite)
            out_rec = {
                "id": rec.get("id", idx),
                "source_text": source_text,
                "language": lang,
                "rewrite": rewrite,
                "teacher_model": model_name,
                "fidelity_check": check.to_dict(),
            }
            if check.passed:
                accepted.append(out_rec)
            else:
                rejected.append(out_rec)
                logger.debug(
                    "Rejected sample id=%s lang=%s reasons=%s",
                    out_rec["id"],
                    lang,
                    check.reasons,
                )

    logger.info(
        "Distillation complete: accepted=%d, rejected=%d", len(accepted), len(rejected)
    )
    return accepted, rejected


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _save_jsonl(records: Sequence[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for teacher distillation."""
    parser = argparse.ArgumentParser(
        description="Distill simple English and Hindi discharge rewrites using Qwen2.5-7B-Instruct (4-bit)."
    )
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--rejected-jsonl", type=Path, default=None)
    parser.add_argument("--model-name", type=str, default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--languages", nargs="+", default=["en", "hi"])
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    return parser


def main() -> None:
    """CLI entrypoint for teacher distillation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args()
    records = _load_jsonl(args.input_jsonl)
    accepted, rejected = distill_dataset(
        input_records=records,
        model_name=args.model_name,
        languages=args.languages,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
    )
    _save_jsonl(accepted, args.output_jsonl)
    if args.rejected_jsonl is not None:
        _save_jsonl(rejected, args.rejected_jsonl)


if __name__ == "__main__":
    main()
