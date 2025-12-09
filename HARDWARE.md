# Hardware Profiles

Optimized configurations for different GPU hardware.

## Quick Reference

| Hardware | VRAM | Max Model (SFT) | Max Model (LoRA 4-bit) |
|----------|------|-----------------|------------------------|
| RTX 4090 | 24GB | 7B | 34B |
| RTX 5090 | 32GB | 8B | 70B |
| DGX Spark | 128GB | 70B | 405B |
| A100 80GB | 80GB | 14B | 70B |
| H100 80GB | 80GB | 14B | 70B |
| H200 141GB | 141GB | 32B | 140B |
| 8×H100 | 640GB | 70B | 405B |
| 8×H200 | 1.1TB | 140B | 405B+ |

---

## Consumer GPUs

### NVIDIA RTX 5090 (32GB GDDR7)

Best for: Development, small-medium model fine-tuning, fast iteration.

```python
# RTX 5090 - SFT (up to 8B models)
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=4,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=28000,
)
```

```python
# RTX 5090 - LoRA (up to 14B models)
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
    sample_packing=True,
)
```

```python
# RTX 5090 - QLoRA 4-bit (up to 70B models)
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
    effective_batch_size=2,
    micro_batch_size=1,
    bf16=True,
)
```

### NVIDIA RTX 4090 (24GB GDDR6X)

Best for: Development, 7B model fine-tuning, LoRA experiments.

```python
# RTX 4090 - SFT (up to 7B models)
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=4,
    learning_rate=2e-5,
    max_seq_len=2048,
    max_tokens_per_gpu=20000,
)
```

```python
# RTX 4090 - QLoRA 4-bit (up to 34B models)
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-32B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,
    lora_r=32,
    lora_alpha=64,
    num_epochs=2,
    learning_rate=1e-4,
    effective_batch_size=2,
    micro_batch_size=1,
    bf16=True,
)
```

---

## Workstation GPUs

### NVIDIA DGX Spark (128GB Unified Memory)

Grace Hopper architecture with unified CPU-GPU memory. Best for: Single-system large model training, 70B full fine-tuning.

```python
# DGX Spark - SFT 70B (uses unified memory)
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=8,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=100000,
)
```

```python
# DGX Spark - OSFT 70B (continual learning)
from training_hub import osft

result = osft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./domain_data.jsonl",
    ckpt_output_dir="./checkpoints",
    unfreeze_rank_ratio=0.2,
    num_epochs=2,
    effective_batch_size=8,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=100000,
)
```

```python
# DGX Spark - LoRA on very large models
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=32,
    lora_alpha=64,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=2,
    bf16=True,
    sample_packing=True,
)
```

**DGX Spark Notes:**
- Unified memory allows larger models than discrete GPUs
- Memory bandwidth (~250 GB/s) lower than HBM-based GPUs
- Best for throughput-tolerant workloads
- Excellent for development and experimentation with large models

### NVIDIA A6000 (48GB GDDR6)

Best for: Professional workstations, 13B full fine-tuning.

```python
# A6000 - SFT (up to 13B models)
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=40000,
)
```

---

## Datacenter GPUs

### NVIDIA A100 80GB

Best for: Production training, 14B full fine-tuning, 70B LoRA.

```python
# A100 80GB - SFT (up to 14B models)
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-14B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=16,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=70000,
)
```

```python
# A100 80GB - LoRA 70B
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=32,
    lora_alpha=64,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=1,
    bf16=True,
)
```

### NVIDIA H100 80GB

Best for: Fast production training, ~2x A100 throughput.

```python
# H100 80GB - SFT with FP8 (if supported)
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-14B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=16,
    learning_rate=2e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=70000,
)
```

**H100 Advantages:**
- FP8 support for 2x memory efficiency
- Higher memory bandwidth (3.35 TB/s vs 2 TB/s)
- Transformer Engine for automatic mixed precision

### NVIDIA H200 141GB

Best for: Large model training, 32B full fine-tuning, 140B LoRA.

```python
# H200 - SFT 32B
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-32B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=16,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=120000,
)
```

```python
# H200 - LoRA on very large models
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-72B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=64,
    lora_alpha=128,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=8,
    micro_batch_size=1,
    bf16=True,
)
```

---

## Multi-GPU Systems

### 8×H100 (DGX H100, 640GB total)

Best for: 70B full fine-tuning, enterprise production.

```python
# 8×H100 - SFT 70B
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=64,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=70000,
    nproc_per_node=8,
)
```

```python
# 8×H100 - OSFT 70B
from training_hub import osft

result = osft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./domain_data.jsonl",
    ckpt_output_dir="./checkpoints",
    unfreeze_rank_ratio=0.25,
    num_epochs=2,
    effective_batch_size=64,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=70000,
    nproc_per_node=8,
)
```

### 8×H200 (1.1TB total)

Best for: Frontier model training, 140B+ models.

```python
# 8×H200 - SFT 70B (high throughput)
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=128,
    learning_rate=1e-5,
    max_seq_len=8192,
    max_tokens_per_gpu=120000,
    nproc_per_node=8,
)
```

---

## Hardware Specifications

| GPU | VRAM | Memory BW | FP16 TFLOPS | Interconnect |
|-----|------|-----------|-------------|--------------|
| RTX 4090 | 24GB GDDR6X | 1.0 TB/s | 165 | PCIe 4.0 |
| RTX 5090 | 32GB GDDR7 | 1.8 TB/s | ~200 | PCIe 5.0 |
| A6000 | 48GB GDDR6 | 0.77 TB/s | 38 | PCIe 4.0 |
| DGX Spark | 128GB unified | ~0.25 TB/s | 134 | NVLink-C2C |
| A100 80GB | 80GB HBM2e | 2.0 TB/s | 312 | NVLink 600GB/s |
| H100 80GB | 80GB HBM3 | 3.35 TB/s | 990 | NVLink 900GB/s |
| H200 | 141GB HBM3e | 4.8 TB/s | 990 | NVLink 900GB/s |

## Choosing Hardware

| Scenario | Recommended |
|----------|-------------|
| Learning/experimentation | RTX 4090 |
| Startup/small team | RTX 5090 or DGX Spark |
| 7-8B production training | A100 80GB |
| 70B full fine-tuning | 8×H100 or DGX Spark |
| Maximum throughput | 8×H200 |
| Budget + large models | QLoRA on RTX 5090 |

## Memory Planning

Use the memory estimator to plan your training:

```bash
# Check if model fits on hardware
python scripts/estimate_memory.py \
    --model meta-llama/Llama-3.1-70B-Instruct \
    --method lora \
    --hardware h100
```

See [SCALE.md](SCALE.md) for multi-node configurations.
