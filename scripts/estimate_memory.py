#!/usr/bin/env python3
"""
Estimate GPU memory requirements for training-hub jobs.

Usage:
    python estimate_memory.py --model Qwen/Qwen2.5-7B-Instruct --method sft
    python estimate_memory.py --model meta-llama/Llama-3.1-70B-Instruct --method lora --lora-r 16
    python estimate_memory.py --model Qwen/Qwen2.5-7B-Instruct --method lora --quantize 4bit
    python estimate_memory.py --model meta-llama/Llama-3.1-70B-Instruct --method sft --hardware h100 --num-gpus 8
    python estimate_memory.py --model Qwen/Qwen2.5-7B-Instruct --method sft --gradient-checkpointing --flash-attention
"""

import argparse
import sys


# Hardware specifications: (vram_gb, memory_bandwidth_tb_s, name)
HARDWARE_SPECS = {
    "rtx-4090": (24, 1.0, "NVIDIA RTX 4090"),
    "rtx-5090": (32, 1.8, "NVIDIA RTX 5090"),
    "a6000": (48, 0.77, "NVIDIA A6000"),
    "dgx-spark": (128, 0.25, "NVIDIA DGX Spark (Grace Hopper)"),
    "a100-40": (40, 1.6, "NVIDIA A100 40GB"),
    "a100-80": (80, 2.0, "NVIDIA A100 80GB"),
    "a100": (80, 2.0, "NVIDIA A100 80GB"),
    "h100": (80, 3.35, "NVIDIA H100 80GB"),
    "h200": (141, 4.8, "NVIDIA H200 141GB"),
}

# Approximate model sizes in billions of parameters
MODEL_SIZES = {
    # Qwen models
    "Qwen/Qwen2.5-0.5B-Instruct": 0.5,
    "Qwen/Qwen2.5-1.5B-Instruct": 1.5,
    "Qwen/Qwen2.5-3B-Instruct": 3,
    "Qwen/Qwen2.5-7B-Instruct": 7,
    "Qwen/Qwen2.5-14B-Instruct": 14,
    "Qwen/Qwen2.5-32B-Instruct": 32,
    "Qwen/Qwen2.5-72B-Instruct": 72,
    # Llama models
    "meta-llama/Llama-3.1-8B-Instruct": 8,
    "meta-llama/Llama-3.1-70B-Instruct": 70,
    "meta-llama/Llama-3.1-405B-Instruct": 405,
    "meta-llama/Llama-3.2-1B-Instruct": 1,
    "meta-llama/Llama-3.2-3B-Instruct": 3,
    # Phi models
    "microsoft/phi-4": 14,
    "microsoft/Phi-3.5-mini-instruct": 3.8,
    # Granite models
    "ibm-granite/granite-3.3-8b-instruct": 8,
    "ibm-granite/granite-3.3-2b-instruct": 2,
    # Mistral models
    "mistralai/Mistral-7B-Instruct-v0.3": 7,
    "mistralai/Mixtral-8x7B-Instruct-v0.1": 47,
}


def estimate_model_memory_gb(params_billions: float, precision: str = "bf16") -> float:
    """Estimate memory for model weights."""
    bytes_per_param = {"fp32": 4, "bf16": 2, "fp16": 2, "int8": 1, "int4": 0.5, "fp8": 1}
    return params_billions * bytes_per_param.get(precision, 2)


def estimate_sft_memory(
    params_billions: float,
    batch_size: int = 1,
    seq_len: int = 2048,
    gradient_checkpointing: bool = False,
    flash_attention: bool = False,
) -> dict:
    """Estimate memory for full SFT training."""
    # Model weights (bf16)
    model_mem = estimate_model_memory_gb(params_billions, "bf16")

    # Optimizer states (Adam: 2x model size for fp32 momentum/variance)
    optimizer_mem = params_billions * 4 * 2  # 2 states, fp32

    # Gradients (bf16)
    gradient_mem = estimate_model_memory_gb(params_billions, "bf16")

    # Activations (rough estimate)
    # ~2 bytes per parameter per token in sequence
    activation_mem = (params_billions * seq_len * batch_size * 2) / 1024  # GB

    # Apply optimizations
    if gradient_checkpointing:
        # Gradient checkpointing reduces activation memory by ~60-70%
        activation_mem *= 0.35

    if flash_attention:
        # Flash attention reduces attention memory by ~40%
        activation_mem *= 0.6

    total = model_mem + optimizer_mem + gradient_mem + activation_mem

    return {
        "model_weights": model_mem,
        "optimizer_states": optimizer_mem,
        "gradients": gradient_mem,
        "activations": activation_mem,
        "total": total,
        "optimizations": {
            "gradient_checkpointing": gradient_checkpointing,
            "flash_attention": flash_attention,
        },
    }


def estimate_lora_memory(
    params_billions: float,
    lora_r: int = 16,
    quantize: str | None = None,
    batch_size: int = 1,
    seq_len: int = 2048,
    flash_attention: bool = False,
) -> dict:
    """Estimate memory for LoRA training."""
    # Base model precision
    if quantize == "4bit":
        model_mem = estimate_model_memory_gb(params_billions, "int4")
    elif quantize == "8bit":
        model_mem = estimate_model_memory_gb(params_billions, "int8")
    else:
        model_mem = estimate_model_memory_gb(params_billions, "bf16")

    # LoRA parameters (much smaller than full model)
    # Rough estimate: rank * hidden_dim * num_layers * 2 (A and B matrices)
    # For a typical model: ~0.5-2% of model params with rank 16-64
    hidden_dim_estimate = 4096 * (params_billions / 7) ** 0.5  # Scale with model size
    num_layers_estimate = 32 * (params_billions / 7) ** 0.3
    lora_params_billions = (lora_r * hidden_dim_estimate * num_layers_estimate * 2 * 4) / 1e9  # 4 modules typically

    # LoRA optimizer states (only for LoRA params)
    optimizer_mem = lora_params_billions * 4 * 2  # Adam states in fp32

    # Gradients (only for LoRA params)
    gradient_mem = lora_params_billions * 2  # bf16

    # Activations (still needed for full forward pass, but less than full training)
    activation_mem = (params_billions * seq_len * batch_size * 2) / 1024 * 0.4

    if flash_attention:
        activation_mem *= 0.6

    total = model_mem + optimizer_mem + gradient_mem + activation_mem

    return {
        "model_weights": model_mem,
        "lora_params_gb": lora_params_billions * 2,  # bf16
        "optimizer_states": optimizer_mem,
        "gradients": gradient_mem,
        "activations": activation_mem,
        "total": total,
        "quantization": quantize,
    }


def estimate_osft_memory(
    params_billions: float,
    unfreeze_ratio: float = 0.25,
    batch_size: int = 1,
    seq_len: int = 2048,
    gradient_checkpointing: bool = False,
    flash_attention: bool = False,
) -> dict:
    """Estimate memory for OSFT training."""
    model_mem = estimate_model_memory_gb(params_billions, "bf16")

    # OSFT updates a subset of parameters
    trainable_params = params_billions * unfreeze_ratio

    optimizer_mem = trainable_params * 4 * 2
    gradient_mem = trainable_params * 2

    activation_mem = (params_billions * seq_len * batch_size * 2) / 1024

    if gradient_checkpointing:
        activation_mem *= 0.35

    if flash_attention:
        activation_mem *= 0.6

    total = model_mem + optimizer_mem + gradient_mem + activation_mem

    return {
        "model_weights": model_mem,
        "trainable_params_gb": trainable_params * 2,
        "optimizer_states": optimizer_mem,
        "gradients": gradient_mem,
        "activations": activation_mem,
        "total": total,
    }


def get_model_size(model_name: str) -> float | None:
    """Get model size in billions of parameters."""
    if model_name in MODEL_SIZES:
        return MODEL_SIZES[model_name]

    # Try to extract from name
    name_lower = model_name.lower()
    for size_str in ["0.5b", "1b", "1.5b", "2b", "3b", "7b", "8b", "13b", "14b", "32b", "70b", "72b", "405b"]:
        if size_str in name_lower:
            return float(size_str.replace("b", ""))

    return None


def get_hardware_recommendation(total_mem: float, method: str, quantize: str | None) -> list[str]:
    """Get hardware recommendations based on memory requirements."""
    recommendations = []

    # Find suitable single GPUs
    suitable_gpus = []
    for hw_id, (vram, bw, name) in HARDWARE_SPECS.items():
        if total_mem <= vram * 0.9:  # 90% utilization
            suitable_gpus.append((hw_id, vram, name))

    if suitable_gpus:
        # Sort by VRAM (smallest suitable first)
        suitable_gpus.sort(key=lambda x: x[1])
        best = suitable_gpus[0]
        recommendations.append(f"Single GPU: {best[2]} ({best[1]}GB)")
    else:
        # Need multi-GPU
        for hw_id in ["h200", "h100", "a100"]:
            vram = HARDWARE_SPECS[hw_id][0]
            num_gpus = int(total_mem / (vram * 0.85)) + 1
            if num_gpus <= 8:
                name = HARDWARE_SPECS[hw_id][2]
                recommendations.append(f"Multi-GPU: {num_gpus}× {name}")
                break
        else:
            recommendations.append("Multi-node cluster required")

    # Method-specific suggestions
    if method == "sft" and total_mem > 24:
        recommendations.append("Consider LoRA for lower memory requirements")

    if method == "lora" and not quantize and total_mem > 24:
        recommendations.append("Add --quantize 4bit to reduce memory further")

    return recommendations


def check_hardware_fit(total_mem: float, hardware: str, num_gpus: int) -> dict:
    """Check if configuration fits on specified hardware."""
    if hardware not in HARDWARE_SPECS:
        return {"fits": None, "error": f"Unknown hardware: {hardware}"}

    vram, bw, name = HARDWARE_SPECS[hardware]
    total_vram = vram * num_gpus
    usable_vram = total_vram * 0.9  # 90% utilization target

    fits = total_mem <= usable_vram
    utilization = (total_mem / total_vram) * 100 if total_vram > 0 else 0

    return {
        "fits": fits,
        "hardware_name": name,
        "vram_per_gpu": vram,
        "total_vram": total_vram,
        "usable_vram": usable_vram,
        "utilization": utilization,
        "headroom": usable_vram - total_mem,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Estimate GPU memory for training-hub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic estimation
  python estimate_memory.py --model Qwen/Qwen2.5-7B-Instruct --method sft

  # Check fit on specific hardware
  python estimate_memory.py --model meta-llama/Llama-3.1-70B-Instruct --method sft --hardware h100 --num-gpus 8

  # LoRA with quantization
  python estimate_memory.py --model meta-llama/Llama-3.1-70B-Instruct --method lora --quantize 4bit

  # With optimizations
  python estimate_memory.py --model Qwen/Qwen2.5-14B-Instruct --method sft --gradient-checkpointing --flash-attention
        """,
    )
    parser.add_argument("--model", "-m", required=True, help="Model name or path")
    parser.add_argument("--method", required=True, choices=["sft", "lora", "osft"], help="Training method")
    parser.add_argument("--params", "-p", type=float, help="Model size in billions (if not auto-detected)")
    parser.add_argument("--batch-size", "-b", type=int, default=1, help="Batch size per GPU")
    parser.add_argument("--seq-len", "-s", type=int, default=2048, help="Sequence length")

    # LoRA options
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank (for lora method)")
    parser.add_argument("--quantize", choices=["4bit", "8bit"], help="Quantization (for lora method)")

    # OSFT options
    parser.add_argument("--unfreeze-ratio", type=float, default=0.25, help="OSFT unfreeze ratio")

    # Optimization options
    parser.add_argument("--gradient-checkpointing", "--gc", action="store_true", help="Enable gradient checkpointing")
    parser.add_argument("--flash-attention", "--fa", action="store_true", help="Enable flash attention")

    # Hardware options
    parser.add_argument(
        "--hardware", "-hw",
        choices=list(HARDWARE_SPECS.keys()),
        help="Target hardware for fit check",
    )
    parser.add_argument("--num-gpus", "-n", type=int, default=1, help="Number of GPUs")

    args = parser.parse_args()

    # Get model size
    params = args.params or get_model_size(args.model)
    if params is None:
        print(f"Could not determine model size for '{args.model}'")
        print("Please specify with --params <billions>")
        sys.exit(1)

    print(f"Model: {args.model}")
    print(f"Parameters: {params}B")
    print(f"Method: {args.method.upper()}")
    print(f"Batch size: {args.batch_size}, Seq len: {args.seq_len}")

    # Estimate memory
    if args.method == "sft":
        estimates = estimate_sft_memory(
            params, args.batch_size, args.seq_len,
            args.gradient_checkpointing, args.flash_attention
        )
    elif args.method == "lora":
        estimates = estimate_lora_memory(
            params, args.lora_r, args.quantize,
            args.batch_size, args.seq_len, args.flash_attention
        )
        print(f"LoRA rank: {args.lora_r}")
        if args.quantize:
            print(f"Quantization: {args.quantize}")
    elif args.method == "osft":
        estimates = estimate_osft_memory(
            params, args.unfreeze_ratio,
            args.batch_size, args.seq_len,
            args.gradient_checkpointing, args.flash_attention
        )
        print(f"Unfreeze ratio: {args.unfreeze_ratio}")

    # Print optimizations
    if args.gradient_checkpointing or args.flash_attention:
        print("\nOptimizations:")
        if args.gradient_checkpointing:
            print("  - Gradient checkpointing: enabled")
        if args.flash_attention:
            print("  - Flash attention: enabled")

    print()
    print("=" * 50)
    print("MEMORY ESTIMATES (approximate)")
    print("=" * 50)

    for key, value in estimates.items():
        if key in ("optimizations", "quantization"):
            continue
        if key == "total":
            print("-" * 50)
        if isinstance(value, (int, float)):
            print(f"{key.replace('_', ' ').title():.<40} {value:>6.1f} GB")

    total = estimates["total"]

    # Check hardware fit if specified
    if args.hardware:
        print()
        print("=" * 50)
        print("HARDWARE FIT CHECK")
        print("=" * 50)

        fit_result = check_hardware_fit(total, args.hardware, args.num_gpus)

        print(f"Hardware: {fit_result['hardware_name']}")
        print(f"GPUs: {args.num_gpus}")
        print(f"VRAM per GPU: {fit_result['vram_per_gpu']} GB")
        print(f"Total VRAM: {fit_result['total_vram']} GB")
        print(f"Required: {total:.1f} GB")
        print(f"Utilization: {fit_result['utilization']:.1f}%")
        print()

        if fit_result["fits"]:
            print(f"✓ FITS - {fit_result['headroom']:.1f} GB headroom")
        else:
            deficit = total - fit_result["usable_vram"]
            print(f"✗ DOES NOT FIT - need {deficit:.1f} GB more")

            # Suggest solutions
            print("\nSuggestions:")
            if args.method == "sft":
                print("  - Use LoRA instead of full fine-tuning")
                print("  - Enable --gradient-checkpointing")
                print("  - Enable --flash-attention")
            elif args.method == "lora" and not args.quantize:
                print("  - Add --quantize 4bit")
            print(f"  - Increase --num-gpus (currently {args.num_gpus})")

    # General recommendations
    print()
    print("=" * 50)
    print("RECOMMENDATIONS")
    print("=" * 50)

    recommendations = get_hardware_recommendation(total, args.method, args.quantize)
    for rec in recommendations:
        print(f"  • {rec}")

    # Optimizations not yet applied
    if not args.gradient_checkpointing and args.method in ("sft", "osft"):
        gc_estimate = estimate_sft_memory(
            params, args.batch_size, args.seq_len, True, args.flash_attention
        )
        savings = total - gc_estimate["total"]
        if savings > 5:
            print(f"  • Enable gradient checkpointing: saves ~{savings:.0f} GB")

    if not args.flash_attention:
        fa_estimate = estimate_sft_memory(
            params, args.batch_size, args.seq_len, args.gradient_checkpointing, True
        ) if args.method == "sft" else estimate_lora_memory(
            params, args.lora_r, args.quantize, args.batch_size, args.seq_len, True
        )
        savings = total - fa_estimate["total"]
        if savings > 2:
            print(f"  • Enable flash attention: saves ~{savings:.0f} GB")


if __name__ == "__main__":
    main()
