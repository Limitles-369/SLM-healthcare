"""Baseline runners for Clinical SLM Evaluation (Task 1 & Task 2).

Implements the three required baselines:
  (a) Simple non-LLM baseline (no model):
      - Task 1: Context-keyword / frequency dictionary + regex for Indian clinical
        shorthand (OD, BD, TDS, QID, HS, SOS, PRN, c/o, h/o, r/v, SOB, etc.)
        and common clinical abbreviations.
      - Task 2: Rule-based medical jargon replacement + simple template formatting
        for plain-language English (~13yo reading level) and Hindi discharge notes.
  (b) Base model 0-shot runner: Qwen/Qwen2.5-1.5B-Instruct (4-bit, no fine-tuning).
  (c) Open 7B instruct 0-shot runner: Qwen/Qwen2.5-7B-Instruct (4-bit, no fine-tuning).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
except ImportError:  # Allow non-LLM baseline to run even without GPU/torch deps
    torch = None  # type: ignore[assignment]
    AutoModelForCausalLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    BitsAndBytesConfig = None  # type: ignore[assignment]


BASE_1_5B_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
TEACHER_7B_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


# ---------------------------------------------------------------------------
# (a) Non-LLM Rule-Based / Dictionary Baseline
# ---------------------------------------------------------------------------

# Maps abbreviations (case-insensitive key) to a list of (context_keywords, expansion).
# The first entry with an empty keyword tuple serves as the default / most frequent sense.
ABBREVIATION_LEXICON: Dict[str, List[Tuple[Tuple[str, ...], str]]] = {
    "od": [
        (("eye", "ophth", "vision", "drop", "gtt", "cataract", "cornea"), "right eye (oculus dexter)"),
        (("tab", "cap", "mg", "mcg", "dose", "daily", "morning", "breakfast", "rx", "po"), "once daily"),
        ((), "once daily"),
    ],
    "bd": [
        (("tab", "cap", "mg", "ml", "dose", "metformin", "amoxicillin", "twice", "rx", "po"), "twice daily"),
        ((), "twice daily"),
    ],
    "bid": [
        ((), "twice daily"),
    ],
    "tds": [
        (("tab", "cap", "mg", "ml", "thrice", "three", "paracetamol", "rx", "po"), "three times daily"),
        ((), "three times daily"),
    ],
    "tid": [
        ((), "three times daily"),
    ],
    "qid": [
        ((), "four times daily"),
    ],
    "hs": [
        (("sleep", "night", "bed", "bedtime", "insomnia", "zolpidem", "atorvastatin"), "at bedtime"),
        ((), "at bedtime"),
    ],
    "sos": [
        (("pain", "fever", "needed", "severe", "headache", "paracetamol", "if"), "if needed (as required)"),
        ((), "if needed"),
    ],
    "prn": [
        ((), "as needed"),
    ],
    "stat": [
        ((), "immediately"),
    ],
    "po": [
        ((), "by mouth (orally)"),
    ],
    "iv": [
        ((), "intravenous"),
    ],
    "im": [
        ((), "intramuscular"),
    ],
    "sc": [
        ((), "subcutaneous"),
    ],
    "c/o": [
        ((), "complaining of"),
    ],
    "h/o": [
        ((), "history of"),
    ],
    "k/c/o": [
        ((), "known case of"),
    ],
    "r/v": [
        (("opd", "follow", "review", "days", "week", "clinic"), "review / follow-up"),
        ((), "review"),
    ],
    "f/u": [
        ((), "follow-up"),
    ],
    "sob": [
        (("breath", "dyspnea", "chest", "asthma", "copd", "wheez", "spo2", "lungs"), "shortness of breath"),
        ((), "shortness of breath"),
    ],
    "dm2": [
        ((), "type 2 diabetes mellitus"),
    ],
    "t2dm": [
        ((), "type 2 diabetes mellitus"),
    ],
    "htn": [
        ((), "hypertension"),
    ],
    "cad": [
        ((), "coronary artery disease"),
    ],
    "ckd": [
        ((), "chronic kidney disease"),
    ],
    "uti": [
        ((), "urinary tract infection"),
    ],
    "urti": [
        ((), "upper respiratory tract infection"),
    ],
    "t.": [
        ((), "tablet"),
    ],
    "tab": [
        ((), "tablet"),
    ],
    "cap": [
        ((), "capsule"),
    ],
    "inj.": [
        ((), "injection"),
    ],
    "inj": [
        ((), "injection"),
    ],
    "syp.": [
        ((), "syrup"),
    ],
    "syp": [
        ((), "syrup"),
    ],
    "bp": [
        (("mmhg", "systolic", "diastolic", "hypertension", "pulse", "vitals", "/"), "blood pressure"),
        ((), "blood pressure"),
    ],
    "pr": [
        (("bpm", "pulse", "vitals", "hr", "bp", "min"), "pulse rate"),
        (("rectal", "bleed", "exam", "per"), "per rectum"),
        ((), "pulse rate"),
    ],
    "spo2": [
        ((), "oxygen saturation"),
    ],
    "fbs": [
        ((), "fasting blood sugar"),
    ],
    "ppbs": [
        ((), "postprandial blood sugar"),
    ],
    "rbs": [
        ((), "random blood sugar"),
    ],
    "hba1c": [
        ((), "glycated hemoglobin"),
    ],
    "cbc": [
        ((), "complete blood count"),
    ],
    "lft": [
        ((), "liver function test"),
    ],
    "kft": [
        ((), "kidney function test"),
    ],
    "rft": [
        ((), "renal function test"),
    ],
    "pt": [
        (("inr", "coag", "bleed", "prothrombin", "warfarin", "lab"), "prothrombin time"),
        (("physio", "rehab", "exercise", "mobility", "therapy"), "physiotherapy"),
        (("year", "old", "male", "female", "admitted", "ward"), "patient"),
        ((), "prothrombin time"),
    ],
    "mi": [
        (("chest", "ecg", "troponin", "stemi", "cardiac", "heart", "angina"), "myocardial infarction"),
        ((), "myocardial infarction"),
    ],
    "ms": [
        (("valve", "mitral", "echo", "murmur", "heart"), "mitral stenosis"),
        (("neuro", "mri", "relapse", "demyelinating", "optic"), "multiple sclerosis"),
        (("pain", "joint", "ortho"), "musculoskeletal"),
        ((), "multiple sclerosis"),
    ],
    "ra": [
        (("joint", "arthritis", "rf", "anti-ccp", "morning stiffness", "swelling"), "rheumatoid arthritis"),
        (("atrium", "heart", "echo", "cardiac"), "right atrium"),
        ((), "rheumatoid arthritis"),
    ],
    "pe": [
        (("dvt", "lung", "ctpa", "sob", "embol", "pleuritic", "d-dimer"), "pulmonary embolism"),
        (("exam", "vitals", "physical"), "physical examination"),
        ((), "pulmonary embolism"),
    ],
}

# Medical jargon replacement dictionary for Task 2 (English plain-language)
ENGLISH_JARGON_MAP: List[Tuple[str, str]] = [
    (r"\bmyocardial infarction\b", "heart attack"),
    (r"\bhypertension\b", "high blood pressure"),
    (r"\bhypotension\b", "low blood pressure"),
    (r"\bhyperglycemia\b", "high blood sugar"),
    (r"\bhypoglycemia\b", "low blood sugar"),
    (r"\bdyspnea\b", "shortness of breath"),
    (r"\bsob\b", "shortness of breath"),
    (r"\bpyrexia\b", "fever"),
    (r"\bfebrile\b", "having a fever"),
    (r"\bafebrile\b", "without fever"),
    (r"\bedema\b", "swelling"),
    (r"\bcepha?lalgia\b", "headache"),
    (r"\bemesis\b", "vomiting"),
    (r"\bnausea\b", "feeling sick to your stomach"),
    (r"\banalgesic\b", "pain reliever"),
    (r"\bantipyretic\b", "fever reducer"),
    (r"\bantibiotic\b", "infection medicine"),
    (r"\bambulate\b", "walk"),
    (r"\bpost-?operatively\b", "after surgery"),
    (r"\bpre-?operatively\b", "before surgery"),
    (r"\bsubcutaneous(?:ly)?\b", "under the skin"),
    (r"\bintravenous(?:ly)?\b", "through a vein"),
    (r"\borally\b", "by mouth"),
    (r"\bpo\b", "by mouth"),
    (r"\bod\b", "once a day"),
    (r"\bbd\b", "twice a day"),
    (r"\bbid\b", "twice a day"),
    (r"\btds\b", "three times a day"),
    (r"\btid\b", "three times a day"),
    (r"\bqid\b", "four times a day"),
    (r"\bhs\b", "at bedtime"),
    (r"\bsos\b", "only if needed"),
    (r"\bprn\b", "as needed"),
    (r"\bc/o\b", "complaining of"),
    (r"\bh/o\b", "history of"),
    (r"\br/v\b", "follow-up visit"),
    (r"\bf/u\b", "follow-up"),
    (r"\bt\.\s*", "Tablet "),
    (r"\btab\.?\b", "Tablet"),
    (r"\bcap\.?\b", "Capsule"),
    (r"\binj\.?\b", "Injection"),
    (r"\bsyp\.?\b", "Syrup"),
]

HINDI_JARGON_MAP: List[Tuple[str, str]] = [
    (r"\bod\b", "दिन में एक बार"),
    (r"\bbd\b|\bbid\b", "दिन में दो बार"),
    (r"\btds\b|\btid\b", "दिन में तीन बार"),
    (r"\bqid\b", "दिन में चार बार"),
    (r"\bhs\b", "रात को सोने से पहले"),
    (r"\bsos\b|\bprn\b", "जरूरत पड़ने पर"),
    (r"\btab\.?\b|\bt\.\s*", "गोली "),
    (r"\bcap\.?\b", "कैप्सूल"),
    (r"\bsyp\.?\b", "सिरप"),
    (r"\binj\.?\b", "इंजेक्शन"),
    (r"\bhypertension\b|\bhtn\b", "हाई ब्लड प्रेशर"),
    (r"\bdiabetes\b|\bdm2\b", "शुगर (डायबिटीज)"),
    (r"\bfever\b|\bpyrexia\b", "बुखार"),
    (r"\bpain\b", "दर्द"),
    (r"\bfollow[- ]?up\b|\br/v\b|\bf/u\b", "दोबारा जांच"),
]


class RuleBasedBaseline:
    """(a) Simple non-LLM baseline using regex, keyword rules, and templates."""

    name: str = "non_llm_rule_based"

    def expand_abbreviation(
        self,
        sentence: str,
        abbreviation: str,
        candidates: Optional[Sequence[str]] = None,
    ) -> str:
        """Predict expansion for an abbreviation given its sentence context."""
        abbr_key = abbreviation.strip().lower()
        sent_lower = sentence.lower()

        # If candidates are provided, first try matching lexicon against context & candidates
        lex_entries = ABBREVIATION_LEXICON.get(abbr_key) or ABBREVIATION_LEXICON.get(abbr_key.rstrip("."))
        predicted: Optional[str] = None
        if lex_entries:
            for keywords, expansion in lex_entries:
                if not keywords or any(kw in sent_lower for kw in keywords):
                    predicted = expansion
                    break

        if candidates:
            # Score candidates by token overlap with predicted expansion or context
            if predicted:
                pred_tokens = set(re.findall(r"[a-z0-9]+", predicted.lower()))
                best_cand = max(
                    candidates,
                    key=lambda c: len(pred_tokens & set(re.findall(r"[a-z0-9]+", c.lower()))),
                )
                if len(pred_tokens & set(re.findall(r"[a-z0-9]+", best_cand.lower()))) > 0:
                    return best_cand
            # Fallback: pick candidate with highest token overlap with sentence
            sent_tokens = set(re.findall(r"[a-z0-9]+", sent_lower))
            return max(
                candidates,
                key=lambda c: len(sent_tokens & set(re.findall(r"[a-z0-9]+", c.lower()))),
            )

        return predicted if predicted else abbreviation

    def rewrite_discharge(self, clinical_note: str, language: str = "en") -> str:
        """Rewrite a clinical/discharge note into plain English or simple Hindi."""
        text = clinical_note.strip()
        lang = language.strip().lower()

        if lang.startswith("hi"):
            for pattern, replacement in HINDI_JARGON_MAP:
                text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
            text = re.sub(r"\s+", " ", text).strip()
            return (
                "सरल भाषा में छुट्टी का सारांश:\n"
                f"{text}\n"
                "कृपया सभी दवाइयाँ डॉक्टर के बताए अनुसार लें और किसी भी गंभीर लक्षण पर तुरंत अस्पताल आएं।"
            )

        for pattern, replacement in ENGLISH_JARGON_MAP:
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        text = re.sub(r"\s+", " ", text).strip()
        return (
            "Simple Discharge Summary:\n"
            f"{text}\n"
            "Please take all medicines exactly as prescribed and contact your doctor right away if symptoms worsen."
        )


# ---------------------------------------------------------------------------
# (b) & (c) 4-bit Zero-Shot LLM Runners (Qwen2.5-1.5B-Instruct & 7B-Instruct)
# ---------------------------------------------------------------------------

class ZeroShotLLMBaseline:
    """4-bit quantized zero-shot runner for Qwen2.5-Instruct models."""

    def __init__(
        self,
        model_id: str,
        max_new_tokens: int = 256,
        load_in_4bit: bool = True,
    ) -> None:
        if torch is None or AutoModelForCausalLM is None or AutoTokenizer is None:
            raise ImportError(
                "transformers, torch, and bitsandbytes are required for ZeroShotLLMBaseline."
            )
        self.model_id = model_id
        self.name = f"zero_shot_{model_id.split('/')[-1]}"
        self.max_new_tokens = max_new_tokens

        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
        }
        if load_in_4bit and torch.cuda.is_available():
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self.model = AutoModelForCausalLM.from_pretrained(model_id, **model_kwargs)
        self.model.eval()

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> str:
        """Run single-turn chat inference using the model's chat template."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": temperature > 0.0,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature

        with torch.no_grad():
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def expand_abbreviation(
        self,
        sentence: str,
        abbreviation: str,
        candidates: Optional[Sequence[str]] = None,
    ) -> str:
        """Zero-shot clinical abbreviation expansion."""
        system_prompt = (
            "You are a clinical NLP assistant. Expand the target medical abbreviation "
            "based on the sentence context. Reply ONLY with the exact expansion phrase."
        )
        cand_text = f"\nCandidate expansions: {', '.join(candidates)}" if candidates else ""
        user_prompt = (
            f"Sentence: {sentence}\n"
            f"Target abbreviation: {abbreviation}{cand_text}\n"
            "Exact expansion:"
        )
        return self.generate(system_prompt, user_prompt)

    def rewrite_discharge(self, clinical_note: str, language: str = "en") -> str:
        """Zero-shot plain-language discharge note rewriting."""
        if language.strip().lower().startswith("hi"):
            system_prompt = (
                "You are a helpful medical communication assistant. Rewrite the clinical note "
                "into simple, clear Hindi that a patient can understand. Preserve all numbers, "
                "medicine doses, units, frequencies, and warning signs exactly."
            )
        else:
            system_prompt = (
                "You are a helpful medical communication assistant. Rewrite the clinical note "
                "into simple English (~13-year-old reading level, Flesch-Kincaid Grade 7-8). "
                "Preserve all numbers, medicine doses, units, frequencies, and warning signs exactly."
            )
        user_prompt = f"Clinical note:\n{clinical_note}\n\nPlain-language rewrite:"
        return self.generate(system_prompt, user_prompt)


def build_baseline(baseline_type: str, max_new_tokens: int = 256) -> Any:
    """Factory for creating one of the 3 baselines: 'rule', '1.5b', or '7b'."""
    key = baseline_type.strip().lower()
    if key in {"rule", "non_llm", "a"}:
        return RuleBasedBaseline()
    if key in {"1.5b", "base", "b"}:
        return ZeroShotLLMBaseline(BASE_1_5B_MODEL_ID, max_new_tokens=max_new_tokens)
    if key in {"7b", "teacher", "c"}:
        return ZeroShotLLMBaseline(TEACHER_7B_MODEL_ID, max_new_tokens=max_new_tokens)
    raise ValueError(f"Unknown baseline_type '{baseline_type}'. Choose from: rule, 1.5b, 7b.")


def load_jsonl(path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load records from a JSONL file."""
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
            if limit is not None and len(records) >= limit:
                break
    return records


def run_task1_file(
    baseline: Any,
    input_path: Path,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Task 1 abbreviation expansion on a JSONL dataset and compute exact match."""
    records = load_jsonl(input_path, limit=limit)
    predictions: List[Dict[str, Any]] = []
    correct = 0

    for item in records:
        sentence = item.get("sentence") or item.get("text") or ""
        abbr = item.get("abbreviation") or item.get("abbr") or ""
        candidates = item.get("candidates")
        gold = (item.get("expansion") or item.get("label") or "").strip()

        pred = baseline.expand_abbreviation(sentence, abbr, candidates=candidates).strip()
        is_match = pred.lower() == gold.lower() if gold else False
        if is_match:
            correct += 1

        predictions.append({
            "id": item.get("id"),
            "abbreviation": abbr,
            "gold": gold,
            "prediction": pred,
            "exact_match": is_match,
        })

    total = len(records)
    return {
        "baseline": getattr(baseline, "name", str(baseline)),
        "dataset": str(input_path),
        "total": total,
        "exact_match_count": correct,
        "exact_match_accuracy": round(correct / total, 4) if total else 0.0,
        "predictions": predictions,
    }


def run_task2_file(
    baseline: Any,
    input_path: Path,
    language: str = "en",
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Task 2 discharge note rewriting on a JSONL dataset."""
    records = load_jsonl(input_path, limit=limit)
    outputs: List[Dict[str, Any]] = []

    for item in records:
        source_note = (
            item.get("clinical_note")
            or item.get("source")
            or item.get("text")
            or item.get("transcription")
            or ""
        )
        lang = item.get("language", language)
        rewrite = baseline.rewrite_discharge(source_note, language=lang)
        outputs.append({
            "id": item.get("id"),
            "language": lang,
            "source": source_note,
            "reference": item.get("reference") or item.get("target") or "",
            "prediction": rewrite,
        })

    return {
        "baseline": getattr(baseline, "name", str(baseline)),
        "dataset": str(input_path),
        "total": len(outputs),
        "predictions": outputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run clinical SLM baselines.")
    parser.add_argument("--baseline", choices=["rule", "1.5b", "7b"], required=True)
    parser.add_argument("--task", choices=["task1", "task2"], required=True)
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file.")
    parser.add_argument("--language", default="en", help="Target language for Task 2 (en/hi).")
    parser.add_argument("--limit", type=int, default=None, help="Optional max samples.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    runner = build_baseline(args.baseline, max_new_tokens=args.max_new_tokens)
    if args.task == "task1":
        result = run_task1_file(runner, args.input, limit=args.limit)
    else:
        result = run_task2_file(runner, args.input, language=args.language, limit=args.limit)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"Saved {args.baseline} {args.task} results to {args.output}")


if __name__ == "__main__":
    main()
