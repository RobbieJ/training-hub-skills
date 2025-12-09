# Model Configurations

Pre-tested configurations for popular model families with training-hub.

## Quick Reference

| Model | Parameters | Min VRAM (LoRA) | Min VRAM (SFT) |
|-------|------------|-----------------|----------------|
| Llama 3.2 1B | 1B | 8 GB | 16 GB |
| Llama 3.2 3B | 3B | 12 GB | 32 GB |
| Llama 3.1 8B | 8B | 16 GB | 80 GB |
| Llama 3.1 70B | 70B | 48 GB (4-bit) | 640 GB |
| Qwen 2.5 7B | 7B | 16 GB | 80 GB |
| Qwen 2.5 14B | 14B | 24 GB | 160 GB |
| Qwen 2.5 72B | 72B | 48 GB (4-bit) | 640 GB |
| Granite 3.3 8B | 8B | 16 GB | 80 GB |
| Phi-4 | 14B | 24 GB | 160 GB |
| Mistral 7B | 7B | 16 GB | 80 GB |

---

## Llama 3.1 Family

### Llama 3.1 8B Instruct

```python
# SFT - Requires 80GB+ (A100/H100)
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=60000,
)
```

```python
# LoRA - Works on 24GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=2,
    bf16=True,
    sample_packing=True,
)
```

### Llama 3.1 70B Instruct

```python
# LoRA with QLoRA - Works on 48GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,
    lora_r=64,
    lora_alpha=128,
    num_epochs=2,
    learning_rate=1e-4,
    effective_batch_size=8,
    micro_batch_size=1,
    bf16=True,
)
```

```python
# Full SFT - Requires 8×H100 or similar
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=64,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=60000,
    nproc_per_node=8,
)
```

### Llama 3.2 3B Instruct

Smaller model ideal for edge deployment and experimentation.

```python
# SFT - Works on 32GB GPUs
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.2-3B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=16,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=28000,
)
```

```python
# LoRA - Works on 16GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.2-3B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=16,
    micro_batch_size=4,
    bf16=True,
)
```

---

## Qwen 2.5 Family

### Qwen 2.5 7B Instruct

```python
# SFT - Requires 80GB+ GPU
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=60000,
)
```

```python
# LoRA - Works on 24GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=2,
    bf16=True,
    sample_packing=True,
)
```

### Qwen 2.5 14B Instruct

```python
# LoRA - Works on 32GB GPUs (RTX 5090)
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-14B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=4,
    micro_batch_size=1,
    bf16=True,
)
```

### Qwen 2.5 72B Instruct

```python
# QLoRA - Works on 48GB+ GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-72B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,
    lora_r=64,
    lora_alpha=128,
    num_epochs=2,
    learning_rate=1e-4,
    effective_batch_size=4,
    micro_batch_size=1,
    bf16=True,
)
```

---

## IBM Granite Family

### Granite 3.3 8B Instruct

```python
# SFT - Requires 80GB+ GPU
from training_hub import sft

result = sft(
    model_path="ibm-granite/granite-3.3-8b-instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=60000,
)
```

```python
# LoRA - Works on 24GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="ibm-granite/granite-3.3-8b-instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=2,
    bf16=True,
)
```

### Granite 3.3 2B Instruct

Compact model for resource-constrained environments.

```python
# SFT - Works on 24GB GPUs
from training_hub import sft

result = sft(
    model_path="ibm-granite/granite-3.3-2b-instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=16,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=20000,
)
```

---

## Microsoft Phi Family

### Phi-4 (14B)

```python
# LoRA - Works on 32GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="microsoft/phi-4",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=4,
    micro_batch_size=1,
    bf16=True,
)
```

---

## Mistral Family

### Mistral 7B Instruct v0.3

```python
# LoRA - Works on 24GB GPUs
from training_hub import lora_sft

result = lora_sft(
    model_path="mistralai/Mistral-7B-Instruct-v0.3",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=2,
    bf16=True,
)
```

### Mixtral 8x7B Instruct (MoE)

```python
# QLoRA - Requires 48GB+ due to MoE architecture
from training_hub import lora_sft

result = lora_sft(
    model_path="mistralai/Mixtral-8x7B-Instruct-v0.1",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,
    lora_r=32,
    lora_alpha=64,
    num_epochs=2,
    learning_rate=1e-4,
    effective_batch_size=4,
    micro_batch_size=1,
    bf16=True,
)
```

---

## OSFT Configurations

For continual learning without catastrophic forgetting.

### Domain Adaptation (8B Model)

```python
from training_hub import osft

result = osft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./domain_data.jsonl",
    ckpt_output_dir="./checkpoints",
    unfreeze_rank_ratio=0.25,  # Conservative
    num_epochs=2,
    effective_batch_size=16,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=50000,
)
```

### Small Dataset (Preserve Base Capabilities)

```python
from training_hub import osft

result = osft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./small_dataset.jsonl",  # < 10k samples
    ckpt_output_dir="./checkpoints",
    unfreeze_rank_ratio=0.15,  # Very conservative
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=1e-5,  # Lower LR
    max_seq_len=2048,
    max_tokens_per_gpu=40000,
)
```

---

## Model Selection Guide

| Use Case | Recommended Model | Method |
|----------|------------------|--------|
| Edge deployment | Llama 3.2 3B, Granite 2B | SFT or LoRA |
| General fine-tuning | Llama 3.1 8B, Qwen 2.5 7B | LoRA |
| High quality, more VRAM | Qwen 2.5 14B, Phi-4 | LoRA |
| Maximum capability | Llama 3.1 70B, Qwen 2.5 72B | QLoRA |
| Continual learning | Any instruct model | OSFT |
| Code tasks | Qwen 2.5 Coder variants | LoRA |

## Access Requirements

Some models require accepting terms:

```bash
# Login to HuggingFace
huggingface-cli login

# For Llama models, accept terms at:
# https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct
```

Models with gated access:
- meta-llama/* (Llama family)
- mistralai/* (Mistral family)
