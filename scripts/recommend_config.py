#!/usr/bin/env python3
"""
Recommend optimal training configuration for model + hardware combination.

Usage:
    python recommend_config.py --model meta-llama/Llama-3.1-8B-Instruct --hardware rtx-5090
    python recommend_config.py --model meta-llama/Llama-3.1-70B-Instruct --hardware h100 --num-gpus 8
    python recommend_config.py --model Qwen/Qwen2.5-7B-Instruct --hardware dgx-spark --output python
"""

import argparse
import json
import sys

# Hardware specifications: (vram_gb, memory_bandwidth_tb_s, name, is_datacenter)
HARDWARE_SPECS = {
    "rtx-4090": (24, 1.0, "NVIDIA RTX 4090", False),
    "rtx-5090": (32, 1.8, "NVIDIA RTX 5090", False),
    "a6000": (48, 0.77, "NVIDIA A6000", False),
    "dgx-spark": (128, 0.25, "NVIDIA DGX Spark", False),
    "a100-40": (40, 1.6, "NVIDIA A100 40GB", True),
    "a100-80": (80, 2.0, "NVIDIA A100 80GB", True),
    "a100": (80, 2.0, "NVIDIA A100 80GB", True),
    "h100": (80, 3.35, "NVIDIA H100 80GB", True),
    "h200": (141, 4.8, "NVIDIA H200 141GB", True),
}

# Model sizes in billions
MODEL_SIZES = {
    "Qwen/Qwen2.5-0.5B-Instruct": 0.5,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.5,
    "Qwen/Qwen2.5-3B-Instruct": 3,
    "Qwen/Qwen2.5-7B-Instruct": 7,
    "Qwen/Qwen2.5-14B-Instruct": 14,
    "Qwen/Qwen2.5-32B-Instruct": 32,
    "Qwen/Qwen2.5-72B-Instruct": 72,
    "meta-llama/Llama-3.1-8B-Instruct": 8,
    "meta-llama/Llama-3.1-70B-Instruct": 70,
    "meta-llama/Llama-3.1-405B-Instruct": 405,
    "meta-llama/Llama-3.2-1B-Instruct": 1,
    "meta-llama/Llama-3.2-3B-Instruct": 3,
    "microsoft/phi-4": 14,
    "ibm-granite/granite-3.3-8b-instruct": 8,
    "ibm-granite/granite-3.3-2b-instruct": 2,
    "mistralai/Mistral-7B-Instruct-v0.3": 7,
    "mistralai/Mixtral-8x7B-Instruct-v0.1": 47,
}


def get_model_size(model_name: str) -> float | None:
    """Get model size in billions of parameters."""
    if model_name in MODEL_SIZES:
        return MODEL_SIZES[model_name]

    name_lower = model_name.lower()
    for size_str in ["0.5b", "1b", "1.5b", "2b", "3b", "7b", "8b", "13b", "14b", "32b", "70b", "72b", "405b"]:
        if size_str in name_lower:
            return float(size_str.replace("b", ""))
    return None


def estimate_memory_gb(params_b: float, precision: str = "bf16") -> float:
    """Estimate model memory in GB."""
    bytes_per_param = {"fp32": 4, "bf16": 2, "fp16": 2, "int8": 1, "int4": 0.5}
    return params_b * bytes_per_param.get(precision, 2)


def recommend_config(
    model: str,
    hardware: str,
    num_gpus: int = 1,
    params: float | None = None,
    prefer_method: str | None = None,
) -> dict:
    """Generate recommended training configuration."""

    if hardware not in HARDWARE_SPECS:
        return {"error": f"Unknown hardware: {hardware}"}

    vram_per_gpu, bandwidth, hw_name, is_datacenter = HARDWARE_SPECS[hardware]
    total_vram = vram_per_gpu * num_gpus

    model_params = params or get_model_size(model)
    if model_params is None:
        return {"error": f"Could not determine model size for {model}"}

    # Estimate memory requirements for different methods
    model_mem_bf16 = estimate_memory_gb(model_params, "bf16")
    model_mem_4bit = estimate_memory_gb(model_params, "int4")

    # Full SFT memory: model + optimizer (2x fp32) + gradients + activations
    sft_mem = model_mem_bf16 + (model_params * 8) + model_mem_bf16 + (model_params * 4)

    # LoRA memory: model + small optimizer/gradients + activations
    lora_mem = model_mem_bf16 + (model_params * 2)

    # QLoRA memory: 4-bit model + small optimizer/gradients + activations
    qlora_mem = model_mem_4bit + (model_params * 1.5)

    # Determine best method
    usable_vram = total_vram * 0.85  # 85% target utilization

    if prefer_method:
        method = prefer_method
    elif sft_mem <= usable_vram:
        method = "sft"
    elif lora_mem <= usable_vram:
        method = "lora"
    elif qlora_mem <= usable_vram:
        method = "qlora"
    else:
        method = "qlora"  # Default to most memory-efficient

    # Generate configuration
    config = {
        "model_path": model,
        "method": method,
        "hardware": hw_name,
        "num_gpus": num_gpus,
        "total_vram_gb": total_vram,
        "estimated_memory_gb": round(
            sft_mem if method == "sft" else (lora_mem if method == "lora" else qlora_mem), 1
        ),
    }

    # Method-specific parameters
    if method == "sft":
        # Calculate max_tokens_per_gpu based on available memory
        # Leave ~20% headroom for activations scaling
        available_for_tokens = (usable_vram - model_mem_bf16 - model_params * 10) * 0.8
        max_tokens = max(10000, int(available_for_tokens * 1000))

        config["training_params"] = {
            "num_epochs": 2 if model_params > 30 else 3,
            "effective_batch_size": min(32, num_gpus * 4),
            "learning_rate": 1e-5 if model_params > 30 else 2e-5,
            "max_seq_len": 4096 if total_vram > 100 else 2048,
            "max_tokens_per_gpu": max_tokens,
        }

        if num_gpus > 1:
            config["training_params"]["nproc_per_node"] = num_gpus

        config["code"] = f'''from training_hub import sft

result = sft(
    model_path="{model}",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs={config["training_params"]["num_epochs"]},
    effective_batch_size={config["training_params"]["effective_batch_size"]},
    learning_rate={config["training_params"]["learning_rate"]},
    max_seq_len={config["training_params"]["max_seq_len"]},
    max_tokens_per_gpu={config["training_params"]["max_tokens_per_gpu"]},'''

        if num_gpus > 1:
            config["code"] += f'''
    nproc_per_node={num_gpus},'''

        config["code"] += '''
)'''

    elif method == "lora":
        # LoRA configuration
        lora_r = 32 if model_params > 30 else 16
        lora_alpha = lora_r * 2

        config["training_params"] = {
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "num_epochs": 3,
            "effective_batch_size": min(16, num_gpus * 4),
            "micro_batch_size": 2 if total_vram > 50 else 1,
            "learning_rate": 2e-4,
            "bf16": True,
            "sample_packing": True,
        }

        config["code"] = f'''from training_hub import lora_sft

result = lora_sft(
    model_path="{model}",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r={lora_r},
    lora_alpha={lora_alpha},
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size={config["training_params"]["effective_batch_size"]},
    micro_batch_size={config["training_params"]["micro_batch_size"]},
    bf16=True,
    sample_packing=True,
)'''

        if num_gpus > 1:
            config["launch_command"] = f"torchrun --nproc-per-node={num_gpus} train.py"

    else:  # qlora
        lora_r = 64 if model_params > 30 else 32
        lora_alpha = lora_r * 2

        config["training_params"] = {
            "load_in_4bit": True,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "num_epochs": 2,
            "effective_batch_size": min(8, num_gpus * 2),
            "micro_batch_size": 1,
            "learning_rate": 1e-4,
            "bf16": True,
        }

        config["code"] = f'''from training_hub import lora_sft

result = lora_sft(
    model_path="{model}",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,
    lora_r={lora_r},
    lora_alpha={lora_alpha},
    num_epochs=2,
    learning_rate=1e-4,
    effective_batch_size={config["training_params"]["effective_batch_size"]},
    micro_batch_size=1,
    bf16=True,
)'''

        if num_gpus > 1:
            config["launch_command"] = f"torchrun --nproc-per-node={num_gpus} train.py"

    # Add notes
    config["notes"] = []

    if method != "sft" and sft_mem <= total_vram * 1.5:
        config["notes"].append(
            f"Full SFT possible with {int(sft_mem / 0.85 / vram_per_gpu) + 1} GPUs"
        )

    if method == "qlora":
        config["notes"].append("QLoRA: Lower memory but may need more epochs for convergence")

    if model_params > 30 and num_gpus == 1:
        config["notes"].append("Consider multi-GPU for faster training")

    fit_percentage = (config["estimated_memory_gb"] / total_vram) * 100
    if fit_percentage > 80:
        config["notes"].append("Memory utilization high - reduce batch size if OOM occurs")

    return config


def format_output(config: dict, output_format: str) -> str:
    """Format configuration output."""
    if "error" in config:
        return f"Error: {config['error']}"

    if output_format == "json":
        return json.dumps(config, indent=2)

    elif output_format == "python":
        return config.get("code", "# No code generated")

    else:  # text
        lines = [
            "=" * 60,
            "RECOMMENDED CONFIGURATION",
            "=" * 60,
            f"Model: {config['model_path']}",
            f"Method: {config['method'].upper()}",
            f"Hardware: {config['hardware']} × {config['num_gpus']}",
            f"Total VRAM: {config['total_vram_gb']} GB",
            f"Estimated Memory: {config['estimated_memory_gb']} GB",
            "",
            "-" * 60,
            "TRAINING PARAMETERS",
            "-" * 60,
        ]

        for key, value in config.get("training_params", {}).items():
            lines.append(f"  {key}: {value}")

        if "launch_command" in config:
            lines.extend(["", f"Launch: {config['launch_command']}"])

        lines.extend(["", "-" * 60, "CODE", "-" * 60, config.get("code", "")])

        if config.get("notes"):
            lines.extend(["", "-" * 60, "NOTES", "-" * 60])
            for note in config["notes"]:
                lines.append(f"  • {note}")

        return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Recommend optimal training configuration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Get config for RTX 5090
  python recommend_config.py --model meta-llama/Llama-3.1-8B-Instruct --hardware rtx-5090

  # Multi-GPU H100 setup
  python recommend_config.py --model meta-llama/Llama-3.1-70B-Instruct --hardware h100 --num-gpus 8

  # Output as Python code only
  python recommend_config.py --model Qwen/Qwen2.5-7B-Instruct --hardware dgx-spark --output python

  # Force specific method
  python recommend_config.py --model Qwen/Qwen2.5-7B-Instruct --hardware rtx-4090 --method lora
        """,
    )
    parser.add_argument("--model", "-m", required=True, help="Model name or HuggingFace path")
    parser.add_argument(
        "--hardware", "-hw", required=True,
        choices=list(HARDWARE_SPECS.keys()),
        help="Target hardware"
    )
    parser.add_argument("--num-gpus", "-n", type=int, default=1, help="Number of GPUs")
    parser.add_argument("--params", "-p", type=float, help="Model size in billions (if not auto-detected)")
    parser.add_argument(
        "--method",
        choices=["sft", "lora", "qlora"],
        help="Force specific training method"
    )
    parser.add_argument(
        "--output", "-o",
        choices=["text", "json", "python"],
        default="text",
        help="Output format"
    )

    args = parser.parse_args()

    config = recommend_config(
        model=args.model,
        hardware=args.hardware,
        num_gpus=args.num_gpus,
        params=args.params,
        prefer_method=args.method,
    )

    print(format_output(config, args.output))

    if "error" in config:
        sys.exit(1)


if __name__ == "__main__":
    main()
