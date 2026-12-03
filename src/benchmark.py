"""Efficiency benchmarking script for GPU VRAM (4-bit & 8-bit) and CPU inference speed.

Measures:
- System CPU, RAM, OS, and GPU specs.
- Peak GPU VRAM via `torch.cuda.max_memory_allocated()` in MB and GB at 4-bit and 8-bit,
  verifying the <= 8 GB VRAM deployment budget.
- CPU inference speed in tokens/sec.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, Optional


_DEFAULT_PROMPT = (
    "Rewrite this clinical discharge note in simple English for a 13-year-old "
    "without changing any doses or warnings: "
    "Tab. Metformin 500 mg BD after meals. Tab. Amlodipine 5 mg OD. "
    "Return immediately to ER if fever > 102F or chest pain."
)


def _get_cpu_model() -> str:
    """Return CPU model string across Linux/macOS/Windows."""
    if os.path.exists("/proc/cpuinfo"):
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def _get_total_ram_gb() -> Optional[float]:
    """Return total system RAM in GB using psutil or /proc/meminfo."""
    try:
        import psutil  # type: ignore

        return round(psutil.virtual_memory().total / (1024**3), 2)
    except ImportError:
        pass

    if os.path.exists("/proc/meminfo"):
        try:
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        kb = int(line.split()[1])
                        return round(kb / (1024**2), 2)
        except (OSError, ValueError):
            pass
    return None


def get_system_specs() -> Dict[str, Any]:
    """Collect system CPU, RAM, OS, Python, and optional GPU specs."""
    specs: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_model": _get_cpu_model(),
        "cpu_logical_cores": os.cpu_count(),
        "ram_total_gb": _get_total_ram_gb(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_total_vram_gb": None,
        "torch_version": None,
    }

    try:
        import torch

        specs["torch_version"] = torch.__version__
        specs["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            specs["gpu_name"] = props.name
            specs["gpu_total_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    return specs


def benchmark_gpu_vram(
    model_id: str,
    quantization: str = "4bit",
    adapter_path: Optional[str] = None,
    prompt: str = _DEFAULT_PROMPT,
    max_new_tokens: int = 64,
    vram_budget_gb: float = 8.0,
) -> Dict[str, Any]:
    """Measure peak GPU VRAM during model load + generation at 4-bit or 8-bit.

    Args:
        model_id: HuggingFace model identifier or local path.
        quantization: Either "4bit" or "8bit".
        adapter_path: Optional LoRA adapter path.
        prompt: Input prompt for generation.
        max_new_tokens: Number of tokens to generate.
        vram_budget_gb: Target VRAM ceiling in GB (default 8.0 GB).

    Returns:
        Dictionary with peak_vram_mb, peak_vram_gb, within_8gb_budget, tokens_per_sec.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        return {
            "quantization": quantization,
            "skipped": True,
            "reason": "CUDA GPU not available.",
        }

    if quantization == "4bit":
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
    elif quantization == "8bit":
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
    else:
        raise ValueError(f"Unsupported quantization '{quantization}'. Use '4bit' or '8bit'.")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto"
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to("cuda")
    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - start)

    gen_tokens = int(outputs.shape[1] - inputs["input_ids"].shape[1])
    peak_bytes = torch.cuda.max_memory_allocated()
    peak_mb = round(peak_bytes / (1024**2), 2)
    peak_gb = round(peak_bytes / (1024**3), 3)

    del model
    del outputs
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "quantization": quantization,
        "skipped": False,
        "peak_vram_mb": peak_mb,
        "peak_vram_gb": peak_gb,
        "within_8gb_budget": peak_gb <= vram_budget_gb,
        "tokens_generated": gen_tokens,
        "latency_sec": round(elapsed, 3),
        "tokens_per_sec": round(gen_tokens / elapsed, 2),
    }


def benchmark_cpu_speed(
    model_id: str,
    adapter_path: Optional[str] = None,
    prompt: str = _DEFAULT_PROMPT,
    max_new_tokens: int = 48,
    num_runs: int = 2,
) -> Dict[str, Any]:
    """Measure CPU inference latency and throughput (tokens/sec)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.float32, device_map={"": "cpu"}
    )
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt")

    # Warmup
    with torch.no_grad():
        _ = model.generate(
            **inputs,
            max_new_tokens=8,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    total_tokens = 0
    total_time = 0.0
    for _ in range(max(1, num_runs)):
        start = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        elapsed = time.perf_counter() - start
        gen_tokens = int(outputs.shape[1] - inputs["input_ids"].shape[1])
        total_tokens += gen_tokens
        total_time += elapsed

    del model
    gc.collect()

    avg_latency = total_time / max(1, num_runs)
    tok_per_sec = total_tokens / max(1e-6, total_time)
    return {
        "skipped": False,
        "num_runs": num_runs,
        "avg_tokens_generated": round(total_tokens / max(1, num_runs), 1),
        "avg_latency_sec": round(avg_latency, 3),
        "tokens_per_sec": round(tok_per_sec, 2),
    }


def run_benchmarks(
    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
    adapter_path: Optional[str] = None,
    run_gpu: bool = True,
    run_cpu: bool = True,
    max_new_tokens: int = 64,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run system specs, 4-bit/8-bit GPU VRAM, and CPU speed benchmarks."""
    report: Dict[str, Any] = {
        "model_id": model_id,
        "adapter_path": adapter_path,
        "system_specs": get_system_specs(),
    }

    if run_gpu:
        report["gpu_4bit"] = benchmark_gpu_vram(
            model_id,
            quantization="4bit",
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
        )
        report["gpu_8bit"] = benchmark_gpu_vram(
            model_id,
            quantization="8bit",
            adapter_path=adapter_path,
            max_new_tokens=max_new_tokens,
        )

    if run_cpu:
        report["cpu"] = benchmark_cpu_speed(
            model_id,
            adapter_path=adapter_path,
            max_new_tokens=min(48, max_new_tokens),
        )

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def main() -> None:
    """CLI entry point for VRAM and CPU benchmarking."""
    parser = argparse.ArgumentParser(description="Benchmark GPU VRAM and CPU speed.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--adapter-path", type=str, default=None)
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--skip-cpu", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--output", type=str, default="outputs/benchmark_report.json")
    args = parser.parse_args()

    report = run_benchmarks(
        model_id=args.model_id,
        adapter_path=args.adapter_path,
        run_gpu=not args.skip_gpu,
        run_cpu=not args.skip_cpu,
        max_new_tokens=args.max_new_tokens,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
