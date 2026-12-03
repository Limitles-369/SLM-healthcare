"""Evaluation module for clinical shorthand expansion, discharge rewriting, and triage.

Covers:
- Task 1: Exact-match accuracy reported separately for MeDAL and Indian 100-item set.
- Task 2: English readability (Flesch-Kincaid Grade Level via textstat, target ~7-8),
  Hindi simplicity metrics (average sentence length, average word length),
  Factual Consistency (% rewrites adding no new clinical numbers/doses/drugs),
  and Omission Rate (% rewrites dropping critical numbers/doses/units/frequencies/red flags).
- Bonus Feature: Token log-probability / predictive entropy confidence scoring,
  precision-vs-coverage curve calculation, and matplotlib plot export for
  clinician human-in-the-loop triage at 100%, 90%, 80%, and 70% coverage.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import textstat  # type: ignore
except ImportError:  # pragma: no cover
    textstat = None


# ---------------------------------------------------------------------------
# Patterns for clinical entity, dose, unit, frequency, and red-flag checks
# ---------------------------------------------------------------------------

_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

_DOSE_UNIT_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*(mg|mcg|ug|g|gm|kg|ml|l|iu|units?|meq|mmol|%|f|c|°f|°c|mmhg|bpm|hours?|hrs?|days?|weeks?|months?)\b",
    re.IGNORECASE,
)

# Canonical frequency groups: any synonym in a group satisfies preservation
_FREQUENCY_GROUPS: Dict[str, Tuple[str, ...]] = {
    "od": ("od", "once daily", "once a day", "1 time a day", "one time a day", "दिन में एक बार"),
    "bd": ("bd", "bid", "twice daily", "twice a day", "two times a day", "2 times a day", "दिन में दो बार"),
    "tds": ("tds", "tid", "thrice daily", "three times daily", "three times a day", "3 times a day", "दिन में तीन बार"),
    "qid": ("qid", "four times daily", "four times a day", "4 times a day", "दिन में चार बार"),
    "hs": ("hs", "at bedtime", "before sleep", "at night", "सोते समय"),
    "sos": ("sos", "prn", "as needed", "when required", "if needed", "ज़रूरत पड़ने पर", "आवश्यकतानुसार"),
    "stat": ("stat", "immediately", "right away", "तुरंत"),
}

_RED_FLAG_TERMS: Tuple[str, ...] = (
    "immediately",
    "emergency",
    "urgent",
    "er",
    "hospital",
    "fever",
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "bleeding",
    "black stools",
    "unconscious",
    "seizure",
    "swelling",
    "hives",
    "vomiting",
    "drowsiness",
    "तुरंत",
    "आपातकालीन",
    "अस्पताल",
    "बुखार",
    "सीने में दर्द",
    "सांस",
)

# Common clinical drug suffixes / drug names to detect hallucinated medications
_COMMON_DRUGS: Tuple[str, ...] = (
    "metformin",
    "insulin",
    "glargine",
    "amlodipine",
    "atenolol",
    "atorvastatin",
    "aspirin",
    "clopidogrel",
    "warfarin",
    "amoxicillin",
    "augmentin",
    "azithromycin",
    "cefixime",
    "ceftriaxone",
    "ciprofloxacin",
    "nitrofurantoin",
    "paracetamol",
    "acetaminophen",
    "ibuprofen",
    "diclofenac",
    "omeprazole",
    "pantoprazole",
    "prednisolone",
    "levothyroxine",
    "ondansetron",
    "furosemide",
    "lisinopril",
    "losartan",
)


# ---------------------------------------------------------------------------
# Task 1: Exact-Match Accuracy (MeDAL and Indian 100-item set separately)
# ---------------------------------------------------------------------------


def normalize_expansion(text: str) -> str:
    """Normalize an abbreviation expansion for exact-match comparison."""
    cleaned = text.strip().lower()
    cleaned = re.sub(r"[^\w\s/-]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def compute_exact_match(
    predictions: Sequence[str],
    references: Sequence[str],
    normalize: bool = True,
) -> Dict[str, Any]:
    """Compute exact-match accuracy for a single dataset split.

    Args:
        predictions: Model predicted expansions.
        references: Ground-truth expansions.
        normalize: Whether to lowercase and normalize whitespace/punctuation.

    Returns:
        Dictionary with exact_match (float in [0, 1]), correct (int), total (int).
    """
    if len(predictions) != len(references):
        raise ValueError(
            f"Length mismatch: {len(predictions)} predictions vs {len(references)} references."
        )
    total = len(references)
    if total == 0:
        return {"exact_match": 0.0, "correct": 0, "total": 0}

    correct = 0
    for pred, ref in zip(predictions, references):
        p = normalize_expansion(pred) if normalize else pred.strip()
        r = normalize_expansion(ref) if normalize else ref.strip()
        if p == r:
            correct += 1

    return {
        "exact_match": round(correct / total, 4),
        "correct": correct,
        "total": total,
    }


def evaluate_task1(
    medal_preds: Sequence[str],
    medal_refs: Sequence[str],
    indian_preds: Sequence[str],
    indian_refs: Sequence[str],
    normalize: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Evaluate Task 1 exact-match accuracy separately on MeDAL and Indian-100."""
    return {
        "medal": compute_exact_match(medal_preds, medal_refs, normalize=normalize),
        "indian_100": compute_exact_match(indian_preds, indian_refs, normalize=normalize),
    }


# ---------------------------------------------------------------------------
# Task 2: Readability, Factual Consistency, and Omission Rate
# ---------------------------------------------------------------------------


def _count_syllables_fallback(word: str) -> int:
    """Estimate English syllable count when textstat is unavailable."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    vowels = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(vowels))


def compute_flesch_kincaid_grade(text: str) -> float:
    """Compute Flesch-Kincaid Grade Level for English text.

    Uses `textstat.flesch_kincaid_grade` when installed, with a deterministic
    pure-Python fallback for environments without textstat.
    """
    if not text or not text.strip():
        return 0.0
    if textstat is not None:
        try:
            return round(float(textstat.flesch_kincaid_grade(text)), 2)
        except (LookupError, OSError):
            # Offline environments without nltk cmudict fall back to pure-Python FK
            pass

    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text)
    if not sentences or not words:
        return 0.0
    syllables = sum(_count_syllables_fallback(w) for w in words)
    grade = 0.39 * (len(words) / len(sentences)) + 11.8 * (syllables / len(words)) - 15.59
    return round(float(grade), 2)


def compute_hindi_readability(text: str) -> Dict[str, float]:
    """Compute Hindi simplicity metrics: avg sentence length and avg word length.

    Splits sentences on Devanagari danda ('।') as well as '.', '?', '!'.
    """
    if not text or not text.strip():
        return {
            "avg_sentence_length": 0.0,
            "avg_word_length": 0.0,
            "sentence_count": 0,
            "word_count": 0,
        }

    sentences = [s.strip() for s in re.split(r"[।.!?]+", text) if s.strip()]
    # Match word tokens (Devanagari or Latin/digits), stripping punctuation
    raw_tokens = re.findall(r"[^\s।.,!?;:\"'()\[\]{}]+", text)
    if not sentences:
        sentences = [text.strip()]
    if not raw_tokens:
        return {
            "avg_sentence_length": 0.0,
            "avg_word_length": 0.0,
            "sentence_count": len(sentences),
            "word_count": 0,
        }

    avg_sent_len = len(raw_tokens) / len(sentences)
    avg_word_len = sum(len(tok) for tok in raw_tokens) / len(raw_tokens)
    return {
        "avg_sentence_length": round(avg_sent_len, 2),
        "avg_word_length": round(avg_word_len, 2),
        "sentence_count": len(sentences),
        "word_count": len(raw_tokens),
    }


def extract_clinical_entities(text: str) -> Dict[str, List[str]]:
    """Extract numbers, dose-unit pairs, frequency tokens, and red-flag terms."""
    lowered = text.lower()
    numbers = _NUMBER_RE.findall(lowered)
    dose_units = [f"{num} {unit.lower()}" for num, unit in _DOSE_UNIT_RE.findall(lowered)]

    frequencies: List[str] = []
    for canonical, variants in _FREQUENCY_GROUPS.items():
        for var in variants:
            pattern = rf"(?<!\w){re.escape(var)}(?!\w)"
            if re.search(pattern, lowered):
                frequencies.append(canonical)
                break

    red_flags = [term for term in _RED_FLAG_TERMS if term in lowered]
    drugs = [
        drug for drug in _COMMON_DRUGS if re.search(rf"\b{re.escape(drug)}\b", lowered)
    ]

    return {
        "numbers": numbers,
        "dose_units": dose_units,
        "frequencies": frequencies,
        "red_flags": red_flags,
        "drugs": drugs,
    }


def check_factual_consistency(source: str, rewrite: str) -> Tuple[bool, List[str]]:
    """Check that rewrite introduces no new clinical numbers, dose-units, or drugs.

    Returns:
        (is_consistent, list_of_hallucinated_items)
    """
    src_ent = extract_clinical_entities(source)
    rew_ent = extract_clinical_entities(rewrite)

    hallucinations: List[str] = []

    src_nums = set(src_ent["numbers"])
    for num in set(rew_ent["numbers"]):
        if num not in src_nums:
            hallucinations.append(f"new_number:{num}")

    src_drugs = set(src_ent["drugs"])
    for drug in set(rew_ent["drugs"]):
        if drug not in src_drugs:
            hallucinations.append(f"new_drug:{drug}")

    src_doses = set(src_ent["dose_units"])
    for dose in set(rew_ent["dose_units"]):
        if dose not in src_doses:
            # Only flag if the number+unit combination wasn't in source
            hallucinations.append(f"new_dose_unit:{dose}")

    return len(hallucinations) == 0, hallucinations


def check_omission(source: str, rewrite: str) -> Tuple[bool, List[str]]:
    """Check whether rewrite drops critical numbers, dose-units, frequencies, or red flags.

    Returns:
        (has_omission, list_of_omitted_items)
    """
    src_ent = extract_clinical_entities(source)
    rew_ent = extract_clinical_entities(rewrite)

    omitted: List[str] = []

    rew_nums = set(rew_ent["numbers"])
    for num in dict.fromkeys(src_ent["numbers"]):
        if num not in rew_nums:
            omitted.append(f"missing_number:{num}")

    rew_doses = set(rew_ent["dose_units"])
    for dose in dict.fromkeys(src_ent["dose_units"]):
        if dose not in rew_doses:
            # Allow slight spacing/unit normalization if exact number is present and unit word appears
            num_part, unit_part = dose.split(" ", 1)
            if not (num_part in rew_nums and unit_part in rewrite.lower()):
                omitted.append(f"missing_dose_unit:{dose}")

    rew_freqs = set(rew_ent["frequencies"])
    for freq in dict.fromkeys(src_ent["frequencies"]):
        if freq not in rew_freqs:
            omitted.append(f"missing_frequency:{freq}")

    # Check red-flag preservation if source had red-flag warning terms
    if src_ent["red_flags"] and not rew_ent["red_flags"]:
        omitted.append(f"missing_red_flag:{src_ent['red_flags'][0]}")

    return len(omitted) > 0, omitted


def evaluate_task2(
    sources: Sequence[str],
    rewrites: Sequence[str],
    lang: str = "en",
    target_fk_range: Tuple[float, float] = (6.0, 9.0),
) -> Dict[str, Any]:
    """Evaluate Task 2 discharge rewriting on readability, factual consistency, and omission rate."""
    if len(sources) != len(rewrites):
        raise ValueError(
            f"Length mismatch: {len(sources)} sources vs {len(rewrites)} rewrites."
        )
    total = len(sources)
    if total == 0:
        return {"total": 0, "factual_consistency_rate": 0.0, "omission_rate": 0.0}

    consistent_count = 0
    omission_count = 0
    consistency_failures: List[Dict[str, Any]] = []
    omission_failures: List[Dict[str, Any]] = []

    fk_scores: List[float] = []
    hi_sent_lens: List[float] = []
    hi_word_lens: List[float] = []

    for idx, (src, rew) in enumerate(zip(sources, rewrites)):
        is_cons, hall = check_factual_consistency(src, rew)
        if is_cons:
            consistent_count += 1
        else:
            consistency_failures.append({"index": idx, "hallucinations": hall})

        has_omit, omitted = check_omission(src, rew)
        if has_omit:
            omission_count += 1
            omission_failures.append({"index": idx, "omitted": omitted})

        if lang == "en":
            fk_scores.append(compute_flesch_kincaid_grade(rew))
        else:
            hi_metrics = compute_hindi_readability(rew)
            hi_sent_lens.append(hi_metrics["avg_sentence_length"])
            hi_word_lens.append(hi_metrics["avg_word_length"])

    result: Dict[str, Any] = {
        "lang": lang,
        "total": total,
        "factual_consistency_rate": round(consistent_count / total, 4),
        "omission_rate": round(omission_count / total, 4),
        "consistency_failures": consistency_failures,
        "omission_failures": omission_failures,
    }

    if lang == "en":
        avg_fk = sum(fk_scores) / len(fk_scores)
        in_target = sum(
            1 for s in fk_scores if target_fk_range[0] <= s <= target_fk_range[1]
        )
        result["readability"] = {
            "flesch_kincaid_grade_avg": round(avg_fk, 2),
            "target_grade_range": list(target_fk_range),
            "within_target_rate": round(in_target / total, 4),
        }
    else:
        result["readability"] = {
            "avg_sentence_length": round(sum(hi_sent_lens) / len(hi_sent_lens), 2),
            "avg_word_length": round(sum(hi_word_lens) / len(hi_word_lens), 2),
        }

    return result


# ---------------------------------------------------------------------------
# Bonus Feature: Confidence Scoring + Precision-vs-Coverage Triage Curve
# ---------------------------------------------------------------------------


def compute_sequence_confidence(
    token_logprobs: Sequence[float],
    token_entropies: Optional[Sequence[float]] = None,
) -> Dict[str, float]:
    """Compute confidence metrics from generated token log-probabilities and entropies.

    Args:
        token_logprobs: Per-token log-probabilities (<= 0.0).
        token_entropies: Optional per-token predictive entropies (>= 0.0).

    Returns:
        Dictionary with mean_logprob, perplexity, length_normalized_prob,
        mean_entropy (if provided), and confidence_score in [0, 1].
    """
    if not token_logprobs:
        return {
            "mean_logprob": 0.0,
            "perplexity": float("inf"),
            "length_normalized_prob": 0.0,
            "mean_entropy": 0.0,
            "confidence_score": 0.0,
        }

    mean_lp = sum(token_logprobs) / len(token_logprobs)
    # Clamp exponent to avoid overflow on extreme negative values
    clamped_lp = max(-50.0, min(0.0, mean_lp))
    norm_prob = math.exp(clamped_lp)
    ppl = math.exp(-clamped_lp)

    if token_entropies:
        mean_ent = sum(token_entropies) / len(token_entropies)
        ent_conf = 1.0 / (1.0 + max(0.0, mean_ent))
        confidence = 0.6 * norm_prob + 0.4 * ent_conf
    else:
        mean_ent = 0.0
        confidence = norm_prob

    return {
        "mean_logprob": round(mean_lp, 4),
        "perplexity": round(ppl, 4),
        "length_normalized_prob": round(norm_prob, 4),
        "mean_entropy": round(mean_ent, 4),
        "confidence_score": round(max(0.0, min(1.0, confidence)), 4),
    }


def score_hf_generation(
    model: Any,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 128,
) -> Dict[str, Any]:
    """Generate text with a HuggingFace causal LM and compute token confidence metrics."""
    import torch  # lazy import for CPU/test compatibility
    import torch.nn.functional as F

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = outputs.sequences[0][prompt_len:]
    scores = outputs.scores or []

    token_logprobs: List[float] = []
    token_entropies: List[float] = []
    for step_logits, tok_id in zip(scores, gen_ids):
        log_probs = F.log_softmax(step_logits[0].float(), dim=-1)
        probs = log_probs.exp()
        entropy = -(probs * log_probs).sum().item()
        token_logprobs.append(float(log_probs[tok_id].item()))
        token_entropies.append(float(entropy))

    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    conf = compute_sequence_confidence(token_logprobs, token_entropies)
    return {"text": text, **conf}


def compute_precision_coverage_curve(
    confidences: Sequence[float],
    correctness: Sequence[bool],
    target_coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7),
) -> Dict[str, Any]:
    """Compute precision-vs-coverage curve and clinician HITL triage table.

    Sorts predictions by descending confidence and evaluates accuracy on the
    top-c fraction of predictions, abstaining (deferring to clinician) on the rest.
    """
    if len(confidences) != len(correctness):
        raise ValueError(
            f"Length mismatch: {len(confidences)} confidences vs {len(correctness)} correctness."
        )
    n = len(confidences)
    if n == 0:
        return {"triage_table": [], "full_curve": {"coverage": [], "precision": []}}

    paired = sorted(
        zip(confidences, correctness), key=lambda x: x[0], reverse=True
    )

    triage_table: List[Dict[str, Any]] = []
    for cov in target_coverages:
        k = max(1, min(n, int(round(cov * n))))
        retained = paired[:k]
        prec = sum(1 for _, ok in retained if ok) / k
        triage_table.append(
            {
                "coverage": round(cov, 2),
                "retained_count": k,
                "abstained_count": n - k,
                "precision": round(prec, 4),
                "confidence_threshold": round(retained[-1][0], 4),
            }
        )

    full_cov: List[float] = []
    full_prec: List[float] = []
    running_correct = 0
    for idx, (_, ok) in enumerate(paired, start=1):
        if ok:
            running_correct += 1
        full_cov.append(round(idx / n, 4))
        full_prec.append(round(running_correct / idx, 4))

    return {
        "triage_table": triage_table,
        "full_curve": {"coverage": full_cov, "precision": full_prec},
    }


def plot_precision_coverage_curve(
    curve_data: Dict[str, Any],
    output_path: str = "outputs/precision_coverage_curve.png",
    title: str = "Clinician Human-in-the-Loop Triage: Precision vs. Coverage",
) -> str:
    """Plot precision-vs-coverage curve with 100%/90%/80%/70% triage markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    full_cov = [c * 100.0 for c in curve_data["full_curve"]["coverage"]]
    full_prec = [p * 100.0 for p in curve_data["full_curve"]["precision"]]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(full_cov, full_prec, color="#1f77b4", linewidth=2, label="Precision-Coverage")

    for row in curve_data.get("triage_table", []):
        cx = row["coverage"] * 100.0
        py = row["precision"] * 100.0
        ax.scatter([cx], [py], color="#d62728", zorder=5, s=60)
        ax.annotate(
            f"{int(cx)}% cov\n{py:.1f}% prec",
            xy=(cx, py),
            xytext=(cx - 6, min(98.0, py + 3.0)),
            fontsize=8,
            ha="center",
        )

    ax.set_xlabel("Coverage (% Automated Without Clinician Review)")
    ax.set_ylabel("Precision / Accuracy (%)")
    ax.set_title(title)
    ax.set_xlim(105, 0)  # High coverage -> selective high-confidence triage
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return str(out)


def main() -> None:
    """CLI entry point for running evaluation from a predictions JSON file."""
    parser = argparse.ArgumentParser(description="Evaluate clinical SLM predictions.")
    parser.add_argument("--input-json", type=str, required=True, help="Path to predictions JSON.")
    parser.add_argument("--output-json", type=str, default="outputs/eval_results.json")
    parser.add_argument("--plot-path", type=str, default="outputs/precision_coverage_curve.png")
    args = parser.parse_args()

    with open(args.input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    results: Dict[str, Any] = {}
    if "task1" in data:
        t1 = data["task1"]
        results["task1"] = evaluate_task1(
            t1.get("medal_preds", []),
            t1.get("medal_refs", []),
            t1.get("indian_preds", []),
            t1.get("indian_refs", []),
        )
    if "task2_en" in data:
        t2e = data["task2_en"]
        results["task2_en"] = evaluate_task2(
            t2e.get("sources", []), t2e.get("rewrites", []), lang="en"
        )
    if "task2_hi" in data:
        t2h = data["task2_hi"]
        results["task2_hi"] = evaluate_task2(
            t2h.get("sources", []), t2h.get("rewrites", []), lang="hi"
        )
    if "confidence_triage" in data:
        ct = data["confidence_triage"]
        curve = compute_precision_coverage_curve(
            ct.get("confidences", []), ct.get("correctness", [])
        )
        results["confidence_triage"] = curve
        if curve["triage_table"]:
            results["plot_path"] = plot_precision_coverage_curve(curve, args.plot_path)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
