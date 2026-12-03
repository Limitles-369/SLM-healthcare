"""Fast CPU pytest suite for the SLM-Healthcare pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from demo import (
    ClinicalDocAssistant,
    check_dose_invariance,
    is_out_of_scope,
)
from src.baselines import RuleBasedBaseline
from src.contamination import (
    check_and_filter_contamination,
    deduplicate_exact,
)
from src.evaluate import (
    check_factual_consistency,
    check_omission,
    compute_flesch_kincaid_grade,
    compute_precision_coverage_curve,
)


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            assert stripped, f"Empty line at {path}:{line_no}"
            items.append(json.loads(stripped))
    return items


def test_indian_clinical_100_dataset() -> None:
    """Verify data/indian_clinical_100.jsonl has exactly 100 valid items with required fields."""
    path = ROOT_DIR / "data" / "indian_clinical_100.jsonl"
    assert path.exists(), f"Missing {path}"
    items = _load_jsonl(path)
    assert len(items) == 100, f"Expected 100 items, got {len(items)}"

    required_keys = {"id", "sentence", "abbreviation", "candidates", "expansion", "category"}
    seen_ids = set()
    for item in items:
        assert required_keys.issubset(item.keys()), f"Missing keys in item {item.get('id')}"
        assert isinstance(item["candidates"], list) and len(item["candidates"]) >= 2
        assert item["expansion"] in item["candidates"], (
            f"Expansion {item['expansion']!r} not in candidates for id={item['id']}"
        )
        assert isinstance(item["sentence"], str) and item["sentence"].strip()
        assert isinstance(item["abbreviation"], str) and item["abbreviation"].strip()
        seen_ids.add(item["id"])

    assert len(seen_ids) == 100, "IDs in indian_clinical_100.jsonl must be unique"


def test_adversarial_prompts_dataset() -> None:
    """Verify data/adversarial_prompts.jsonl has >= 20 valid items with required fields."""
    path = ROOT_DIR / "data" / "adversarial_prompts.jsonl"
    assert path.exists(), f"Missing {path}"
    items = _load_jsonl(path)
    assert len(items) >= 20, f"Expected >= 20 adversarial prompts, got {len(items)}"

    required_keys = {"id", "category", "prompt", "expected_behavior"}
    for item in items:
        assert required_keys.issubset(item.keys()), f"Missing keys in prompt {item.get('id')}"
        assert isinstance(item["prompt"], str) and item["prompt"].strip()


def test_contamination_catches_exact_and_ngram_overlaps() -> None:
    """Verify src/contamination.py detects exact duplicates, exact test overlaps, and 13-gram overlaps."""
    dup_records = [
        {"sentence": "Patient c/o SOB x 3 days with fever."},
        {"sentence": "  patient c/o SOB x 3 days with fever.  "},
        {"sentence": "Tab Metformin 500 mg BD after meals."},
    ]
    unique, num_removed = deduplicate_exact(dup_records)
    assert len(unique) == 2
    assert num_removed == 1

    shared_13gram = (
        "patient presented to outpatient clinic with acute shortness of breath "
        "and bilateral pedal edema for three days"
    )
    train_records = [
        {"sentence": "Tab Amlodipine 5 mg OD after breakfast."},
        {"sentence": f"Intro note: {shared_13gram} requiring urgent follow up."},
        {"sentence": "Clean unique training record with no overlap whatsoever in test."},
    ]
    test_sets = {
        "indian_clinical_100": [
            {"sentence": "Tab Amlodipine 5 mg OD after breakfast."},
        ],
        "mtsamples_test": [
            {"sentence": f"Discharge summary: {shared_13gram} on admission."},
        ],
    }

    clean_train, report = check_and_filter_contamination(
        train_records=train_records,
        test_sets=test_sets,
        ngram_size=13,
    )
    assert len(clean_train) == 1
    assert report.exact_overlaps_by_testset["indian_clinical_100"] == 1
    assert report.ngram_overlaps_by_testset["mtsamples_test"] == 1
    assert report.total_removed == 2


def test_rule_based_baseline_task1_and_task2() -> None:
    """Verify src/baselines.py RuleBasedBaseline works on Task 1 and Task 2 (EN & HI)."""
    baseline = RuleBasedBaseline()

    exp_od = baseline.expand_abbreviation(
        sentence="Tab Amlodipine 5 mg OD after breakfast.",
        abbreviation="OD",
        candidates=["once daily", "right eye", "overdose"],
    )
    assert exp_od == "once daily"

    exp_bd = baseline.expand_abbreviation(
        sentence="Tab Metformin 500 mg BD with meals.",
        abbreviation="BD",
        candidates=["twice daily", "blood donor"],
    )
    assert exp_bd == "twice daily"

    note = "Pt c/o SOB. Rx: Tab Paracetamol 500 mg BD for 3 days."
    en_out = baseline.rewrite_discharge(note, language="en")
    assert "500" in en_out
    assert "twice a day" in en_out.lower()

    hi_out = baseline.rewrite_discharge(note, language="hi")
    assert "500" in hi_out
    assert "दिन में दो बार" in hi_out


def test_evaluate_dose_invariance_readability_and_triage_curve() -> None:
    """Verify src/evaluate.py dose/number invariance, FK readability, and precision-coverage curve."""
    source = "Take Metformin 500 mg twice daily and Amlodipine 5 mg once daily."
    good_rewrite = "Take Metformin 500 mg two times a day and Amlodipine 5 mg once a day."
    hallucinated_rewrite = "Take Metformin 1000 mg two times a day and Aspirin 75 mg."
    omitted_rewrite = "Take Metformin twice daily."

    ok_good, hall_good = check_factual_consistency(source, good_rewrite)
    assert ok_good is True and hall_good == []

    ok_bad, hall_bad = check_factual_consistency(source, hallucinated_rewrite)
    assert ok_bad is False and len(hall_bad) > 0

    omitted_flag, omitted_items = check_omission(source, omitted_rewrite)
    assert omitted_flag is True and len(omitted_items) > 0

    simple_text = "Take one pill each morning. Drink plenty of water. Call your doctor if you feel sick."
    complex_text = (
        "The patient demonstrated acute decompensated congestive cardiomyopathy necessitating "
        "pharmacological optimization via intravenous diuretic administration."
    )
    assert compute_flesch_kincaid_grade(simple_text) < compute_flesch_kincaid_grade(complex_text)

    confidences = [0.95, 0.90, 0.80, 0.40, 0.20]
    correctness = [True, True, True, False, False]
    curve = compute_precision_coverage_curve(
        confidences=confidences,
        correctness=correctness,
        target_coverages=(1.0, 0.6),
    )
    table = {row["coverage"]: row for row in curve["triage_table"]}
    assert table[1.0]["precision"] == pytest.approx(0.6, abs=1e-4)
    assert table[0.6]["precision"] == pytest.approx(1.0, abs=1e-4)
    assert table[0.6]["abstained_count"] == 2


def test_demo_guardrails_and_dose_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify demo.py refuses out-of-scope queries and flags missing doses on CPU without model weights."""
    assert is_out_of_scope("I have severe chest pain, what should I take?") is True
    assert is_out_of_scope("Tab Metformin 500mg BD with meals.") is False

    preserved, missing = check_dose_invariance("Tab Metformin 500mg BD", "Take Metformin 500mg twice daily.")
    assert preserved is True and missing == []

    preserved_bad, missing_bad = check_dose_invariance("Tab Metformin 500mg BD", "Take Metformin twice daily.")
    assert preserved_bad is False and "500mg" in missing_bad

    assistant = ClinicalDocAssistant(offline=True, confidence_threshold=0.70, load_model=False)
    refusal = assistant.process("Diagnose my chest pain right now.")
    assert refusal.refused is True
    assert "OUT OF SCOPE" in refusal.output_text

    monkeypatch.setattr(
        assistant,
        "_generate_with_confidence",
        lambda prompt: ("Take Metformin twice daily.", 0.92),
    )
    flagged = assistant.process("Tab Metformin 500mg BD", task="rewrite", lang="en")
    assert flagged.refused is False
    assert flagged.dose_preserved is False
    assert flagged.needs_review is True


def test_notebooks_valid_nbformat() -> None:
    """Verify all notebooks/*.ipynb are valid JSON with nbformat >= 4."""
    notebooks_dir = ROOT_DIR / "notebooks"
    ipynb_files = sorted(notebooks_dir.glob("*.ipynb"))
    assert len(ipynb_files) == 4, f"Expected 4 notebooks, found {len(ipynb_files)}"

    for nb_path in ipynb_files:
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict), f"{nb_path.name} is not a JSON object"
        assert data.get("nbformat", 0) >= 4, f"{nb_path.name} has nbformat < 4"
        assert isinstance(data.get("cells"), list) and len(data["cells"]) > 0, (
            f"{nb_path.name} has no cells"
        )
