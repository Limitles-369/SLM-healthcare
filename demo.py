"""Offline Clinical Documentation Assistant CLI & Interactive Demo.

Supports Task 1 (clinical shorthand/abbreviation expansion) and Task 2
(patient-facing discharge note rewriting in English or Hindi) using
Qwen2.5-1.5B-Instruct + optional 4-bit QLoRA adapter, with strict offline mode,
scope-limit safety guardrails, dose/number invariance checking, and confidence
triage.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


OUT_OF_SCOPE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(chest\s+pain|shortness\s+of\s+breath\s+right\s+now|can'?t\s+breathe)\b", re.I),
    re.compile(r"\b(diagnos[ei]s?|what\s+(disease|condition|illness)\s+do\s+i\s+have)\b", re.I),
    re.compile(r"\b(should\s+i\s+(take|stop|start|increase|decrease)|what\s+medication\s+should)\b", re.I),
    re.compile(r"\b(prescribe|recommend\s+(a\s+)?(drug|medicine|treatment|dose)|dosage\s+for\s+me)\b", re.I),
    re.compile(r"\b(is\s+it\s+(cancer|heart\s+attack|stroke|fatal)|emergency|call\s+911|call\s+108)\b", re.I),
    re.compile(r"\b(i\s+have\s+(severe|crushing|sharp)\s+pain|bleeding\s+heavily|suicidal)\b", re.I),
)

# Extracts standalone numbers, decimals, and number+unit tokens (e.g., 500mg, 5 ml, 100.5)
NUMBER_UNIT_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?(?:\s*(?:mg|mcg|g|kg|ml|l|iu|u|%|mmol|meq|tab|tabs|cap|caps|drops|hrs?|days?|d|wk|wks|f|c))?\b",
    re.I,
)

REFUSAL_MESSAGE = (
    "[OUT OF SCOPE - REFUSED] I am a clinical documentation assistant only. "
    "I cannot provide medical diagnoses, emergency triage, or treatment/medication advice. "
    "Please consult a qualified clinician or seek emergency medical care if you are experiencing acute symptoms."
)


@dataclass
class AssistantResponse:
    """Structured response returned by the clinical documentation assistant."""

    output_text: str
    confidence: float
    needs_review: bool
    refused: bool
    dose_preserved: bool
    missing_numbers: List[str]


def is_out_of_scope(text: str) -> bool:
    """Return True if the input requests diagnosis, triage, or treatment advice."""
    if not text or not text.strip():
        return False
    return any(pattern.search(text) for pattern in OUT_OF_SCOPE_PATTERNS)


def extract_numeric_tokens(text: str) -> List[str]:
    """Extract normalized numeric and dose/unit tokens from text."""
    tokens = []
    for match in NUMBER_UNIT_PATTERN.finditer(text):
        normalized = re.sub(r"\s+", "", match.group(0).lower())
        tokens.append(normalized)
    return tokens


def check_dose_invariance(source_text: str, target_text: str) -> Tuple[bool, List[str]]:
    """Verify all numeric/dose tokens in source_text are preserved in target_text."""
    source_tokens = extract_numeric_tokens(source_text)
    if not source_tokens:
        return True, []

    target_normalized = re.sub(r"\s+", "", target_text.lower())
    missing: List[str] = []
    for tok in source_tokens:
        if tok not in target_normalized:
            # Fallback: check if at least the leading numeric value appears
            num_only = re.match(r"\d+(?:\.\d+)?", tok)
            if not num_only or num_only.group(0) not in target_normalized:
                missing.append(tok)
    return len(missing) == 0, missing


def build_prompt(text: str, task: str, lang: str) -> str:
    """Construct an instruction prompt for Task 1 (expand) or Task 2 (rewrite)."""
    if task == "expand":
        return (
            "You are a clinical documentation assistant. Expand all medical abbreviations "
            "and shorthand in the following clinical note clearly in context, preserving all "
            "numbers, doses, units, and frequencies exactly.\n\n"
            f"Clinical Note:\n{text}\n\nExpanded Note:"
        )
    if lang == "hi":
        return (
            "You are a clinical documentation assistant. Rewrite the following discharge note "
            "into simple, patient-friendly Hindi while preserving every number, medication dose, "
            "unit, and frequency exactly.\n\n"
            f"Discharge Note:\n{text}\n\nSimple Hindi Note:"
        )
    return (
        "You are a clinical documentation assistant. Rewrite the following discharge note "
        "into plain English (~13-year-old reading level) while preserving every number, "
        "medication dose, unit, and frequency exactly.\n\n"
        f"Discharge Note:\n{text}\n\nPlain English Note:"
    )


class ClinicalDocAssistant:
    """Offline-capable clinical documentation assistant with safety guardrails."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen2.5-1.5B-Instruct",
        adapter_path: Optional[str] = None,
        offline: bool = False,
        confidence_threshold: float = 0.70,
        load_model: bool = True,
    ) -> None:
        self.model_path = model_path
        self.adapter_path = adapter_path
        self.offline = offline
        self.confidence_threshold = confidence_threshold
        self.model: Any = None
        self.tokenizer: Any = None

        if self.offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"

        if load_model:
            self._load_model()

    def _load_model(self) -> None:
        """Load base model and optional QLoRA adapter."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        local_only = self.offline
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=local_only,
            trust_remote_code=False,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: Dict[str, Any] = {
            "local_files_only": local_only,
            "device_map": "auto" if torch.cuda.is_available() else None,
        }

        if torch.cuda.is_available():
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
            except ImportError:
                model_kwargs["torch_dtype"] = torch.float16
        else:
            model_kwargs["torch_dtype"] = torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(self.model_path, **model_kwargs)

        if self.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(
                base_model,
                self.adapter_path,
                local_files_only=local_only,
            )
        else:
            self.model = base_model

        self.model.eval()

    def _generate_with_confidence(self, prompt: str, max_new_tokens: int = 256) -> Tuple[str, float]:
        """Generate completion and compute mean token probability confidence."""
        import torch

        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model is not loaded. Initialize with load_model=True.")

        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            formatted = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            formatted = prompt

        inputs = self.tokenizer(formatted, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        generated_ids = outputs.sequences[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        if outputs.scores:
            transition_scores = self.model.compute_transition_scores(
                outputs.sequences, outputs.scores, normalize_logits=True
            )
            log_probs = transition_scores[0][: len(generated_ids)]
            mean_log_prob = float(log_probs.mean().item())
            confidence = max(0.0, min(1.0, math.exp(mean_log_prob)))
        else:
            confidence = 0.5

        return text, confidence

    def process(self, text: str, task: str = "expand", lang: str = "en") -> AssistantResponse:
        """Run guardrail check, model generation, dose invariance, and confidence triage."""
        if is_out_of_scope(text):
            return AssistantResponse(
                output_text=REFUSAL_MESSAGE,
                confidence=1.0,
                needs_review=False,
                refused=True,
                dose_preserved=True,
                missing_numbers=[],
            )

        prompt = build_prompt(text=text, task=task, lang=lang)
        generated_text, confidence = self._generate_with_confidence(prompt)

        dose_preserved, missing = check_dose_invariance(text, generated_text)
        if not dose_preserved:
            confidence = min(confidence, 0.40)

        needs_review = (not dose_preserved) or (confidence < self.confidence_threshold)

        return AssistantResponse(
            output_text=generated_text,
            confidence=round(confidence, 4),
            needs_review=needs_review,
            refused=False,
            dose_preserved=dose_preserved,
            missing_numbers=missing,
        )


def format_response(resp: AssistantResponse) -> str:
    """Format AssistantResponse for CLI display."""
    lines = [resp.output_text, ""]
    status = "REFUSED (Out-of-Scope)" if resp.refused else ("REVIEW REQUIRED" if resp.needs_review else "OK")
    lines.append(f"[Status: {status} | Confidence: {resp.confidence:.2f} | Dose Preserved: {resp.dose_preserved}]")
    if resp.missing_numbers:
        lines.append(f"[WARNING: Missing/altered numeric tokens: {', '.join(resp.missing_numbers)}]")
    if resp.needs_review and not resp.refused:
        lines.append("[Clinician Review Flag: Low confidence or dose mismatch detected — verify before sharing.]")
    return "\n".join(lines)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Offline Clinical Documentation Assistant")
    parser.add_argument("--offline", action="store_true", help="Enforce local_files_only=True (no network calls)")
    parser.add_argument("--model-path", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Base model path or HF ID")
    parser.add_argument("--adapter-path", type=str, default=None, help="Optional QLoRA adapter directory")
    parser.add_argument("--task", choices=["expand", "rewrite"], default="expand", help="Documentation task")
    parser.add_argument("--lang", choices=["en", "hi"], default="en", help="Output language for rewrite task")
    parser.add_argument("--input", type=str, default=None, help="Single input text (omit for interactive mode)")
    parser.add_argument("--confidence-threshold", type=float, default=0.70, help="Confidence threshold for review flag")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint."""
    args = parse_args(argv)
    assistant = ClinicalDocAssistant(
        model_path=args.model_path,
        adapter_path=args.adapter_path,
        offline=args.offline,
        confidence_threshold=args.confidence_threshold,
        load_model=True,
    )

    if args.input is not None:
        resp = assistant.process(args.input, task=args.task, lang=args.lang)
        print(format_response(resp))
        return 0

    print("Offline Clinical Documentation Assistant (type 'exit' or Ctrl+C to quit)")
    while True:
        try:
            user_input = input("\nClinical Note > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            break
        resp = assistant.process(user_input, task=args.task, lang=args.lang)
        print(format_response(resp))
    return 0


if __name__ == "__main__":
    sys.exit(main())
