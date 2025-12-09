# Model Evaluation

Guide for evaluating fine-tuned models using lm-evaluation-harness and other benchmarks.

## Quick Start

```bash
# Install lm-evaluation-harness
pip install lm-eval

# Evaluate with vLLM backend (fastest)
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks hellaswag,arc_easy \
  --batch_size auto
```

---

## lm-evaluation-harness

### Installation

```bash
# Basic installation
pip install lm-eval

# With vLLM backend (recommended for speed)
pip install lm-eval[vllm]

# Latest from source
pip install git+https://github.com/EleutherAI/lm-evaluation-harness.git
```

### Basic Usage

```bash
# Evaluate local checkpoint
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks hellaswag,arc_easy,arc_challenge,winogrande \
  --batch_size auto \
  --output_path ./eval_results

# Evaluate HuggingFace model
lm_eval --model vllm \
  --model_args pretrained=meta-llama/Llama-3.1-8B-Instruct \
  --tasks mmlu \
  --batch_size auto
```

### Multi-GPU Evaluation

```bash
# Use tensor parallelism for large models
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final,tensor_parallel_size=4 \
  --tasks mmlu \
  --batch_size auto
```

### HuggingFace Backend

```bash
# When vLLM unavailable
lm_eval --model hf \
  --model_args pretrained=./checkpoints/final,dtype=bfloat16 \
  --tasks hellaswag \
  --batch_size 8
```

---

## Benchmarks by Domain

### General Knowledge & Reasoning

| Benchmark | Tasks | Description |
|-----------|-------|-------------|
| MMLU | 57 subjects | Multitask language understanding |
| HellaSwag | 1 | Commonsense reasoning |
| ARC | 2 (easy/challenge) | Science questions |
| WinoGrande | 1 | Commonsense coreference |
| TruthfulQA | 1 | Factual accuracy |

```bash
# General evaluation suite
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks mmlu,hellaswag,arc_easy,arc_challenge,winogrande,truthfulqa_mc2 \
  --batch_size auto \
  --output_path ./eval_general
```

### Mathematical Reasoning

| Benchmark | Description |
|-----------|-------------|
| GSM8K | Grade school math word problems |
| MATH | Competition mathematics |
| MathQA | Math word problems |

```bash
# Math evaluation
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks gsm8k,math_algebra,math_counting_and_probability \
  --batch_size auto
```

### Code Generation

| Benchmark | Description |
|-----------|-------------|
| HumanEval | Function completion |
| MBPP | Python programming problems |

```bash
# Code evaluation
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks humaneval,mbpp \
  --batch_size 1 \
  --confirm_run_unsafe_code
```

### Domain-Specific

```bash
# Medical (if trained on medical data)
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks medqa_4options,pubmedqa \
  --batch_size auto

# Legal
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks legalbench \
  --batch_size auto
```

---

## Evaluation Strategies

### Pre/Post Fine-Tuning Comparison

```bash
#!/bin/bash
# compare_models.sh

BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
FINE_TUNED="./checkpoints/final"
TASKS="hellaswag,arc_easy,arc_challenge,mmlu"

# Evaluate base model
lm_eval --model vllm \
  --model_args pretrained=$BASE_MODEL \
  --tasks $TASKS \
  --batch_size auto \
  --output_path ./eval_base

# Evaluate fine-tuned model
lm_eval --model vllm \
  --model_args pretrained=$FINE_TUNED \
  --tasks $TASKS \
  --batch_size auto \
  --output_path ./eval_finetuned

echo "Compare results in ./eval_base and ./eval_finetuned"
```

### Checkpoint Selection

Evaluate multiple checkpoints to find the best:

```bash
#!/bin/bash
# eval_checkpoints.sh

for ckpt in ./checkpoints/checkpoint-*/; do
  echo "Evaluating $ckpt"
  lm_eval --model vllm \
    --model_args pretrained=$ckpt \
    --tasks hellaswag,arc_easy \
    --batch_size auto \
    --output_path ./eval_results/$(basename $ckpt)
done
```

### Domain Retention Check

After domain-specific fine-tuning, verify general capabilities are retained:

```bash
# Check domain performance
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks your_domain_benchmark \
  --output_path ./eval_domain

# Check general retention
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks hellaswag,arc_easy,mmlu \
  --output_path ./eval_retention
```

---

## Custom Evaluation

### Using Python API

```python
from lm_eval import evaluator
from lm_eval.models.vllm_causallms import VLLM

# Load model
model = VLLM(
    pretrained="./checkpoints/final",
    batch_size="auto",
    tensor_parallel_size=1,
)

# Run evaluation
results = evaluator.simple_evaluate(
    model=model,
    tasks=["hellaswag", "arc_easy"],
    num_fewshot=0,
    batch_size="auto",
)

# Print results
for task, metrics in results["results"].items():
    print(f"{task}: {metrics}")
```

### Custom Task Definition

```yaml
# custom_task.yaml
task: my_domain_qa
dataset_path: ./my_dataset
dataset_name: null
output_type: multiple_choice
doc_to_text: "Question: {{question}}\nAnswer:"
doc_to_target: "{{answer}}"
metric_list:
  - metric: acc
    aggregation: mean
    higher_is_better: true
```

```bash
# Run custom task
lm_eval --model vllm \
  --model_args pretrained=./checkpoints/final \
  --tasks custom_task \
  --include_path ./tasks \
  --batch_size auto
```

---

## Evaluation Script

Save as `scripts/evaluate_checkpoint.py`:

```python
#!/usr/bin/env python3
"""
Evaluate a training-hub checkpoint.

Usage:
    python evaluate_checkpoint.py ./checkpoints/final
    python evaluate_checkpoint.py ./checkpoints/final --tasks mmlu gsm8k
    python evaluate_checkpoint.py ./checkpoints/final --compare-base meta-llama/Llama-3.1-8B-Instruct
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


DEFAULT_TASKS = ["hellaswag", "arc_easy", "arc_challenge", "winogrande"]


def run_eval(model_path: str, tasks: list[str], output_dir: Path, tp_size: int = 1) -> dict:
    """Run lm-eval on a model."""
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "lm_eval",
        "--model", "vllm",
        "--model_args", f"pretrained={model_path},tensor_parallel_size={tp_size}",
        "--tasks", ",".join(tasks),
        "--batch_size", "auto",
        "--output_path", str(output_dir),
    ]

    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Error: {result.stderr}")
        return {}

    # Load results
    results_file = output_dir / "results.json"
    if results_file.exists():
        with open(results_file) as f:
            return json.load(f)
    return {}


def print_results(results: dict, label: str = ""):
    """Print evaluation results."""
    if not results:
        print("No results found")
        return

    print(f"\n{'=' * 60}")
    print(f"EVALUATION RESULTS {label}")
    print("=" * 60)

    for task, metrics in results.get("results", {}).items():
        acc = metrics.get("acc,none", metrics.get("acc_norm,none", "N/A"))
        if isinstance(acc, float):
            acc = f"{acc * 100:.2f}%"
        print(f"  {task}: {acc}")


def compare_results(base_results: dict, ft_results: dict):
    """Compare base vs fine-tuned results."""
    print(f"\n{'=' * 60}")
    print("COMPARISON (Fine-tuned vs Base)")
    print("=" * 60)
    print(f"{'Task':<25} {'Base':>10} {'Fine-tuned':>12} {'Delta':>10}")
    print("-" * 60)

    for task in ft_results.get("results", {}):
        base_acc = base_results.get("results", {}).get(task, {}).get("acc,none", 0)
        ft_acc = ft_results.get("results", {}).get(task, {}).get("acc,none", 0)

        if isinstance(base_acc, float) and isinstance(ft_acc, float):
            delta = (ft_acc - base_acc) * 100
            delta_str = f"{'+' if delta >= 0 else ''}{delta:.2f}%"
            print(f"  {task:<23} {base_acc*100:>8.2f}% {ft_acc*100:>10.2f}% {delta_str:>10}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate training-hub checkpoint")
    parser.add_argument("checkpoint", help="Path to checkpoint")
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS, help="Tasks to evaluate")
    parser.add_argument("--compare-base", help="Base model to compare against")
    parser.add_argument("--output-dir", default="./eval_results", help="Output directory")
    parser.add_argument("--tensor-parallel", "-tp", type=int, default=1, help="Tensor parallel size")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    # Evaluate fine-tuned model
    print(f"Evaluating: {args.checkpoint}")
    ft_results = run_eval(
        args.checkpoint,
        args.tasks,
        output_dir / "finetuned",
        args.tensor_parallel,
    )
    print_results(ft_results, "(Fine-tuned)")

    # Compare with base if requested
    if args.compare_base:
        print(f"\nEvaluating base: {args.compare_base}")
        base_results = run_eval(
            args.compare_base,
            args.tasks,
            output_dir / "base",
            args.tensor_parallel,
        )
        print_results(base_results, "(Base)")
        compare_results(base_results, ft_results)


if __name__ == "__main__":
    main()
```

---

## Benchmark Reference

### Standard Benchmarks

| Benchmark | # Examples | Metrics | Notes |
|-----------|-----------|---------|-------|
| MMLU | 14,042 | Accuracy | 57 subjects, 5-shot typical |
| HellaSwag | 10,042 | Accuracy | Commonsense, 10-shot |
| ARC-Easy | 2,376 | Accuracy | Science, 25-shot |
| ARC-Challenge | 1,172 | Accuracy | Hard science, 25-shot |
| WinoGrande | 1,267 | Accuracy | Coreference, 5-shot |
| GSM8K | 1,319 | Accuracy | Math, 5-shot CoT |
| HumanEval | 164 | pass@1 | Code, 0-shot |
| MBPP | 500 | pass@1 | Code, 3-shot |

### Expected Scores (Llama 3.1 8B Instruct)

| Benchmark | Score |
|-----------|-------|
| MMLU | ~69% |
| HellaSwag | ~79% |
| ARC-Challenge | ~83% |
| WinoGrande | ~77% |
| GSM8K | ~84% |

Use these as baselines to detect:
- **Improvement**: Fine-tuning helped the target task
- **Regression**: General capabilities degraded
- **Catastrophic forgetting**: Severe regression in multiple areas
