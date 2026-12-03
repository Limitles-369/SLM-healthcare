"""Modular QLoRA Supervised Fine-Tuning (SFT) script for Qwen/Qwen2.5-1.5B-Instruct.

Configured for Google Colab T4 (16 GB VRAM) and consumer GPUs:
  - 4-bit NF4 quantization via bitsandbytes (compute dtype: torch.float16, double quant)
  - LoRA r=16, lora_alpha=32, lora_dropout=0.05 on attention + MLP projections
  - trl.SFTTrainer with checkpointing and validation evaluation
  - Exports train/validation loss curve PNG and saved LoRA adapter weights
"""

from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer

try:
    from trl import SFTConfig
except ImportError:  # Older trl fallback
    SFTConfig = None  # type: ignore[assignment,misc]


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class QLoRATrainConfig:
    """Configuration for QLoRA SFT training."""

    model_id: str = DEFAULT_MODEL_ID
    train_file: str = "data/sft_train.jsonl"
    val_file: Optional[str] = "data/sft_val.jsonl"
    output_dir: str = "outputs/qwen2.5-1.5b-clinical-qlora"
    loss_plot_path: str = "outputs/qwen2.5-1.5b-clinical-qlora/loss_curve.png"
    max_seq_length: int = 1024
    num_train_epochs: float = 3.0
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    save_total_limit: int = 3
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 42
    resume_from_checkpoint: Optional[str] = None


def build_bnb_config() -> BitsAndBytesConfig:
    """Create 4-bit NF4 BitsAndBytes quantization config with float16 compute."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def build_lora_config(cfg: QLoRATrainConfig) -> LoraConfig:
    """Create LoRA configuration targeting attention and MLP projections."""
    return LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=LORA_TARGET_MODULES,
    )


def _format_record_to_text(record: Dict[str, Any], tokenizer: Any) -> str:
    """Convert a JSONL SFT record into chat-templated training text."""
    if "messages" in record and isinstance(record["messages"], list):
        return tokenizer.apply_chat_template(
            record["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
    if "text" in record and isinstance(record["text"], str):
        return record["text"]

    system_msg = record.get(
        "system",
        "You are a safe, accurate clinical communication assistant.",
    )
    user_msg = record.get("prompt") or record.get("input") or ""
    assistant_msg = record.get("response") or record.get("output") or record.get("target") or ""
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": assistant_msg},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def load_sft_datasets(
    train_file: str,
    val_file: Optional[str],
    tokenizer: Any,
    val_split_ratio: float = 0.05,
    seed: int = 42,
) -> Tuple[Dataset, Optional[Dataset]]:
    """Load train/validation JSONL datasets and format with chat template."""
    train_ds = load_dataset("json", data_files=train_file, split="train")

    if val_file and Path(val_file).exists():
        val_ds: Optional[Dataset] = load_dataset("json", data_files=val_file, split="train")
    elif len(train_ds) >= 20:
        split = train_ds.train_test_split(test_size=val_split_ratio, seed=seed)
        train_ds = split["train"]
        val_ds = split["test"]
    else:
        val_ds = None

    def _map_fn(batch: Dict[str, List[Any]]) -> Dict[str, List[str]]:
        keys = list(batch.keys())
        n = len(batch[keys[0]]) if keys else 0
        texts: List[str] = []
        for i in range(n):
            rec = {k: batch[k][i] for k in keys}
            texts.append(_format_record_to_text(rec, tokenizer))
        return {"text": texts}

    train_ds = train_ds.map(_map_fn, batched=True, remove_columns=train_ds.column_names)
    if val_ds is not None:
        val_ds = val_ds.map(_map_fn, batched=True, remove_columns=val_ds.column_names)

    return train_ds, val_ds


def plot_loss_curves(log_history: List[Dict[str, Any]], output_path: Path) -> Path:
    """Plot training and validation loss curves from Trainer log_history to PNG."""
    train_steps: List[int] = []
    train_losses: List[float] = []
    eval_steps: List[int] = []
    eval_losses: List[float] = []

    for entry in log_history:
        step = entry.get("step")
        if step is None:
            continue
        if "loss" in entry:
            train_steps.append(int(step))
            train_losses.append(float(entry["loss"]))
        if "eval_loss" in entry:
            eval_steps.append(int(step))
            eval_losses.append(float(entry["eval_loss"]))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(8, 5))
    if train_steps:
        plt.plot(train_steps, train_losses, label="Train Loss", marker="o", markersize=3)
    if eval_steps:
        plt.plot(eval_steps, eval_losses, label="Validation Loss", marker="s", markersize=4)
    plt.xlabel("Training Step")
    plt.ylabel("Loss")
    plt.title("QLoRA SFT Training & Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return output_path


def _build_training_args(cfg: QLoRATrainConfig, has_val: bool) -> Any:
    """Build SFTConfig or TrainingArguments compatible with installed trl/transformers."""
    common_kwargs: Dict[str, Any] = {
        "output_dir": cfg.output_dir,
        "num_train_epochs": cfg.num_train_epochs,
        "per_device_train_batch_size": cfg.per_device_train_batch_size,
        "per_device_eval_batch_size": cfg.per_device_eval_batch_size,
        "gradient_accumulation_steps": cfg.gradient_accumulation_steps,
        "learning_rate": cfg.learning_rate,
        "warmup_ratio": cfg.warmup_ratio,
        "weight_decay": cfg.weight_decay,
        "logging_steps": cfg.logging_steps,
        "save_steps": cfg.save_steps,
        "save_total_limit": cfg.save_total_limit,
        "fp16": torch.cuda.is_available(),
        "bf16": False,
        "optim": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine",
        "report_to": "none",
        "seed": cfg.seed,
        "gradient_checkpointing": True,
    }

    target_cls = SFTConfig if SFTConfig is not None else TrainingArguments
    sig = inspect.signature(target_cls.__init__)

    if has_val:
        if "eval_strategy" in sig.parameters:
            common_kwargs["eval_strategy"] = "steps"
        elif "evaluation_strategy" in sig.parameters:
            common_kwargs["evaluation_strategy"] = "steps"
        common_kwargs["eval_steps"] = cfg.eval_steps
        common_kwargs["load_best_model_at_end"] = True
        common_kwargs["metric_for_best_model"] = "eval_loss"

    if "max_seq_length" in sig.parameters:
        common_kwargs["max_seq_length"] = cfg.max_seq_length
    elif "max_length" in sig.parameters:
        common_kwargs["max_length"] = cfg.max_seq_length
    if "dataset_text_field" in sig.parameters:
        common_kwargs["dataset_text_field"] = "text"

    filtered_kwargs = {k: v for k, v in common_kwargs.items() if k in sig.parameters}
    return target_cls(**filtered_kwargs)


def train_qlora(cfg: QLoRATrainConfig) -> Dict[str, Any]:
    """Run QLoRA SFT training, save adapter + checkpoints, and plot loss curves."""
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = build_bnb_config()
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    lora_config = build_lora_config(cfg)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_ds, val_ds = load_sft_datasets(
        cfg.train_file,
        cfg.val_file,
        tokenizer,
        seed=cfg.seed,
    )
    training_args = _build_training_args(cfg, has_val=val_ds is not None)

    trainer_sig = inspect.signature(SFTTrainer.__init__)
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
    }
    if "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    if "dataset_text_field" in trainer_sig.parameters:
        trainer_kwargs["dataset_text_field"] = "text"
    if "max_seq_length" in trainer_sig.parameters:
        trainer_kwargs["max_seq_length"] = cfg.max_seq_length

    trainer = SFTTrainer(**trainer_kwargs)
    train_result = trainer.train(resume_from_checkpoint=cfg.resume_from_checkpoint)

    adapter_dir = output_dir / "final_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    plot_path = plot_loss_curves(trainer.state.log_history, Path(cfg.loss_plot_path))

    metrics = {
        "train_runtime": train_result.metrics.get("train_runtime"),
        "train_loss": train_result.metrics.get("train_loss"),
        "adapter_dir": str(adapter_dir),
        "loss_plot_path": str(plot_path),
    }
    with (output_dir / "train_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def parse_args() -> QLoRATrainConfig:
    parser = argparse.ArgumentParser(description="Train Qwen2.5-1.5B-Instruct with QLoRA.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--train-file", default="data/sft_train.jsonl")
    parser.add_argument("--val-file", default="data/sft_val.jsonl")
    parser.add_argument("--output-dir", default="outputs/qwen2.5-1.5b-clinical-qlora")
    parser.add_argument("--loss-plot-path", default="outputs/qwen2.5-1.5b-clinical-qlora/loss_curve.png")
    parser.add_argument("--max-seq-length", type=int, default=1024)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", default=None)
    args = parser.parse_args()

    return QLoRATrainConfig(
        model_id=args.model_id,
        train_file=args.train_file,
        val_file=args.val_file,
        output_dir=args.output_dir,
        loss_plot_path=args.loss_plot_path,
        max_seq_length=args.max_seq_length,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
    )


if __name__ == "__main__":
    config = parse_args()
    summary = train_qlora(config)
    print("Training complete:", json.dumps(summary, indent=2))
