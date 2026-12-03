"""Contamination detection and deduplication for SLM-healthcare.

Performs:
  1. Exact normalized SHA-256 hash deduplication (within train and against tests)
  2. 13-gram word shingle overlap checks against held-out test sets
  3. RapidFuzz similarity overlap checks against held-out test sets

Returns structured overlap counts and filtered clean training splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    from rapidfuzz import fuzz  # type: ignore

    HAS_RAPIDFUZZ = True
except ImportError:  # pragma: no cover
    from difflib import SequenceMatcher

    HAS_RAPIDFUZZ = False

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


@dataclass
class ContaminationReport:
    """Summary of deduplication and train/test contamination filtering."""

    total_input: int = 0
    exact_duplicates_within_train: int = 0
    exact_overlaps_by_testset: Dict[str, int] = field(default_factory=dict)
    ngram_overlaps_by_testset: Dict[str, int] = field(default_factory=dict)
    fuzzy_overlaps_by_testset: Dict[str, int] = field(default_factory=dict)
    total_removed: int = 0
    clean_output: int = 0

    def to_dict(self) -> Dict[str, Any]:
        """Convert report to a JSON-serializable dictionary."""
        return asdict(self)


def normalize_text(text: str) -> str:
    """Normalize text for hashing, n-gram, and fuzzy comparisons."""
    lowered = text.lower().strip()
    no_punct = _PUNCT_RE.sub(" ", lowered)
    return _WHITESPACE_RE.sub(" ", no_punct).strip()


def text_sha256(text: str) -> str:
    """Compute SHA-256 hex digest of normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def extract_record_text(record: Dict[str, Any]) -> str:
    """Extract primary clinical text from diverse record schemas."""
    for key in ("source_text", "sentence", "transcription", "text", "question"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    messages = record.get("messages")
    if isinstance(messages, list):
        user_parts = [
            str(m.get("content", "")).strip()
            for m in messages
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        if user_parts:
            return "\n".join(user_parts)
    return json.dumps(record, sort_keys=True, ensure_ascii=False)


def extract_ngrams(text: str, n: int = 13) -> Set[Tuple[str, ...]]:
    """Extract word-level n-grams from normalized text."""
    tokens = normalize_text(text).split()
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def _similarity_score(norm_a: str, norm_b: str) -> float:
    """Compute 0-100 similarity score using rapidfuzz (or SequenceMatcher fallback)."""
    if not norm_a or not norm_b:
        return 0.0
    if HAS_RAPIDFUZZ:
        return float(fuzz.token_set_ratio(norm_a, norm_b))
    return SequenceMatcher(None, norm_a, norm_b).ratio() * 100.0


def deduplicate_exact(
    records: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], int]:
    """Remove exact normalized-text duplicates within a single split.

    Returns:
        Tuple of (deduplicated_records, num_removed).
    """
    seen: Set[str] = set()
    unique: List[Dict[str, Any]] = []
    removed = 0
    for rec in records:
        digest = text_sha256(extract_record_text(rec))
        if digest in seen:
            removed += 1
            continue
        seen.add(digest)
        unique.append(rec)
    return unique, removed


def check_and_filter_contamination(
    train_records: Sequence[Dict[str, Any]],
    test_sets: Dict[str, Sequence[Dict[str, Any]]],
    ngram_size: int = 13,
    fuzzy_threshold: float = 85.0,
    fuzzy_min_tokens: int = 5,
) -> Tuple[List[Dict[str, Any]], ContaminationReport]:
    """Filter train records for exact, 13-gram, and fuzzy overlap against test sets.

    Args:
        train_records: Candidate training records.
        test_sets: Mapping of test-set name (e.g. 'medal_test',
            'indian_clinical_100', 'mtsamples_test') to its records.
        ngram_size: Word shingle size for n-gram overlap (default 13).
        fuzzy_threshold: RapidFuzz token_set_ratio threshold (0-100) to flag overlap.
        fuzzy_min_tokens: Minimum token length for fuzzy check to avoid short-string false positives.

    Returns:
        Tuple of (clean_train_records, ContaminationReport).
    """
    if not HAS_RAPIDFUZZ:
        logger.warning(
            "rapidfuzz is not installed; falling back to difflib.SequenceMatcher. "
            "Install rapidfuzz for fast similarity checks."
        )

    report = ContaminationReport(total_input=len(train_records))
    deduped_train, within_dups = deduplicate_exact(train_records)
    report.exact_duplicates_within_train = within_dups

    test_hashes: Dict[str, Set[str]] = {}
    test_ngrams: Dict[str, Set[Tuple[str, ...]]] = {}
    test_norms: Dict[str, List[str]] = {}

    for name, records in test_sets.items():
        hashes: Set[str] = set()
        ngrams: Set[Tuple[str, ...]] = set()
        norms: List[str] = []
        for rec in records:
            raw = extract_record_text(rec)
            norm = normalize_text(raw)
            hashes.add(hashlib.sha256(norm.encode("utf-8")).hexdigest())
            ngrams.update(extract_ngrams(norm, n=ngram_size))
            if len(norm.split()) >= fuzzy_min_tokens:
                norms.append(norm)
        test_hashes[name] = hashes
        test_ngrams[name] = ngrams
        test_norms[name] = norms
        report.exact_overlaps_by_testset[name] = 0
        report.ngram_overlaps_by_testset[name] = 0
        report.fuzzy_overlaps_by_testset[name] = 0

    clean_train: List[Dict[str, Any]] = []
    for rec in deduped_train:
        raw = extract_record_text(rec)
        norm = normalize_text(raw)
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        rec_ngrams = extract_ngrams(norm, n=ngram_size)
        rec_tokens = norm.split()

        contaminated = False
        for name in test_sets:
            if digest in test_hashes[name]:
                report.exact_overlaps_by_testset[name] += 1
                contaminated = True
                break
            if rec_ngrams and (rec_ngrams & test_ngrams[name]):
                report.ngram_overlaps_by_testset[name] += 1
                contaminated = True
                break
            if len(rec_tokens) >= fuzzy_min_tokens:
                if any(
                    _similarity_score(norm, t_norm) >= fuzzy_threshold
                    for t_norm in test_norms[name]
                ):
                    report.fuzzy_overlaps_by_testset[name] += 1
                    contaminated = True
                    break

        if not contaminated:
            clean_train.append(rec)

    report.clean_output = len(clean_train)
    report.total_removed = report.total_input - report.clean_output
    return clean_train, report


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _save_jsonl(records: Iterable[Dict[str, Any]], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for contamination filtering."""
    parser = argparse.ArgumentParser(
        description="Run exact, 13-gram, and rapidfuzz contamination checks."
    )
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--output-clean-jsonl", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--medal-test-jsonl", type=Path, default=None)
    parser.add_argument(
        "--indian-test-jsonl",
        type=Path,
        default=Path("data/indian_clinical_100.jsonl"),
    )
    parser.add_argument("--mtsamples-test-jsonl", type=Path, default=None)
    parser.add_argument("--ngram-size", type=int, default=13)
    parser.add_argument("--fuzzy-threshold", type=float, default=85.0)
    return parser


def main() -> None:
    """CLI entrypoint for contamination check and clean split export."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args = build_arg_parser().parse_args()

    train_records = _load_jsonl(args.train_jsonl)
    test_sets: Dict[str, List[Dict[str, Any]]] = {}

    for name, path in [
        ("medal_test", args.medal_test_jsonl),
        ("indian_clinical_100", args.indian_test_jsonl),
        ("mtsamples_test", args.mtsamples_test_jsonl),
    ]:
        if path is not None and path.exists():
            test_sets[name] = _load_jsonl(path)
            logger.info("Loaded test set '%s' (%d records) from %s", name, len(test_sets[name]), path)

    clean_train, report = check_and_filter_contamination(
        train_records=train_records,
        test_sets=test_sets,
        ngram_size=args.ngram_size,
        fuzzy_threshold=args.fuzzy_threshold,
    )
    _save_jsonl(clean_train, args.output_clean_jsonl)
    logger.info("Contamination report: %s", json.dumps(report.to_dict(), indent=2))

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
