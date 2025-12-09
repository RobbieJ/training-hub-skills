# Algorithm Reference

Complete parameter reference for all training-hub algorithms.

## SFT (Supervised Fine-Tuning)

Full-parameter fine-tuning via InstructLab backend.

### Core Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_path` | str | HuggingFace model ID or local path |
| `data_path` | str | Path to JSONL training data |
| `ckpt_output_dir` | str | Directory for checkpoints |
| `num_epochs` | int | Training iterations (default: 2) |
| `effective_batch_size` | int | Total batch size across all GPUs |
| `learning_rate` | float | Optimizer step size (default: 2e-5) |
| `max_seq_len` | int | Maximum sequence length (default: 2048) |
| `max_tokens_per_gpu` | int | GPU memory constraint per minibatch |

### Distributed Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `nproc_per_node` | int | GPUs per machine (auto-detected) |
| `nnodes` | int | Total machines |
| `node_rank` | int | Machine identifier (0 for master) |
| `rdzv_endpoint` | str | Master node address:port |
| `rdzv_id` | str | Unique job identifier |

### Full Example

```python
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=45000,
    # Multi-GPU
    nproc_per_node=4
)
```

---

## LoRA (Low-Rank Adaptation)

Memory-efficient fine-tuning via Unsloth backend.

### Core Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_path` | str | HuggingFace model ID or local path |
| `data_path` | str | Path to JSONL training data |
| `ckpt_output_dir` | str | Directory for checkpoints |
| `num_epochs` | int | Training iterations |
| `learning_rate` | float | Optimizer step size (default: 2e-4) |

### LoRA-Specific Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `lora_r` | int | Rank of low-rank matrices (8, 16, 32, 64) |
| `lora_alpha` | int | Scaling factor (typically 2x lora_r) |
| `lora_dropout` | float | Dropout rate (default: 0.0) |
| `target_modules` | list | Layers to adapt (auto-detected if None) |
| `load_in_4bit` | bool | Enable QLoRA 4-bit quantization |

### Batch Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `effective_batch_size` | int | Total batch size across GPUs |
| `micro_batch_size` | int | Per-GPU batch size |

### Performance Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `bf16` | bool | Enable BF16 precision |
| `sample_packing` | bool | Pack samples for efficiency |

### Full Example

```python
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    # LoRA config
    lora_r=16,
    lora_alpha=32,
    lora_dropout=0.0,
    # Training config
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=2,
    # Performance
    bf16=True,
    sample_packing=True
)
```

### QLoRA Example (4-bit)

```python
result = lora_sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,
    lora_r=64,  # Higher rank for QLoRA
    lora_alpha=128,
    learning_rate=1e-4  # Lower LR for QLoRA
)
```

**Multi-GPU:** LoRA requires torchrun:
```bash
torchrun --nproc-per-node=4 training_script.py
```

---

## OSFT (Orthogonal Subspace Fine-Tuning)

Continual learning without catastrophic forgetting via mini-trainer backend.

### Core Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `model_path` | str | HuggingFace model ID or local path |
| `data_path` | str | Path to JSONL training data |
| `ckpt_output_dir` | str | Directory for checkpoints |
| `num_epochs` | int | Training iterations |
| `effective_batch_size` | int | Total batch size |
| `learning_rate` | float | Optimizer step size (default: 2e-5) |
| `max_seq_len` | int | Maximum sequence length |
| `max_tokens_per_gpu` | int | GPU memory constraint |

### OSFT-Specific Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `unfreeze_rank_ratio` | float | Adaptation intensity (0.0-1.0) |
| `unmask_messages` | bool | Include all content in loss (default: False) |
| `use_processed_dataset` | bool | Use pre-tokenized data |
| `osft_memory_efficient_init` | bool | Reduce init memory |

### unfreeze_rank_ratio Guidelines

| Value | Use Case |
|-------|----------|
| 0.1-0.3 | Conservative: small datasets, preserve capabilities |
| 0.3-0.5 | Balanced: moderate adaptation |
| >0.5 | Aggressive: rarely needed |

### Full Example

```python
from training_hub import osft

result = osft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./domain_data.jsonl",
    ckpt_output_dir="./checkpoints",
    # OSFT config
    unfreeze_rank_ratio=0.25,
    unmask_messages=False,
    osft_memory_efficient_init=True,
    # Training config
    num_epochs=2,
    effective_batch_size=16,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=2048
)
```

---

## Object-Oriented API

Alternative to functional API:

```python
from training_hub import create_algorithm, AlgorithmRegistry

# List available algorithms and backends
print(AlgorithmRegistry.list_algorithms())  # ['sft', 'osft', 'lora_sft']
print(AlgorithmRegistry.list_backends('sft'))  # ['instructlab-training']

# Create algorithm instance
sft_algo = create_algorithm('sft', 'instructlab-training')
result = sft_algo.train(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints"
)
```
