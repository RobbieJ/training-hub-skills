# Advanced Training Techniques

Memory optimization and performance techniques for training large models.

## Gradient Checkpointing

Trade compute for memory by recomputing activations during backward pass.

### When to Use

- Training large models on limited VRAM
- OOM errors during backward pass
- Activation memory dominates total memory

### Memory Savings

| Model Size | Without GC | With GC | Savings |
|------------|-----------|---------|---------|
| 7B | ~28 GB activations | ~10 GB | ~65% |
| 14B | ~56 GB activations | ~20 GB | ~65% |
| 70B | ~280 GB activations | ~100 GB | ~65% |

### Usage with training-hub

```python
from training_hub import sft

# Gradient checkpointing is enabled by default in some backends
# Check backend documentation for specific parameter names

result = sft(
    model_path="Qwen/Qwen2.5-14B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=8,
    learning_rate=2e-5,
    max_seq_len=4096,
    # Reduce tokens to account for recomputation overhead
    max_tokens_per_gpu=40000,
)
```

### Manual Implementation (HuggingFace)

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    torch_dtype="bfloat16",
)

# Enable gradient checkpointing
model.gradient_checkpointing_enable()

# Verify
print(f"Gradient checkpointing: {model.is_gradient_checkpointing}")
```

### Trade-offs

| Aspect | Impact |
|--------|--------|
| Memory | -60-70% activation memory |
| Speed | +20-30% training time |
| Convergence | No impact |

---

## Flash Attention

Memory-efficient attention that avoids materializing full attention matrices.

### Requirements

```bash
# Install flash-attn (requires CUDA 11.6+)
pip install flash-attn --no-build-isolation

# Or with specific CUDA version
pip install flash-attn --no-build-isolation --extra-index-url https://download.pytorch.org/whl/cu121
```

### Memory Savings

Standard attention: O(n²) memory for sequence length n
Flash attention: O(n) memory

| Seq Length | Standard | Flash | Savings |
|------------|----------|-------|---------|
| 2048 | 16 MB | 0.5 MB | 97% |
| 4096 | 64 MB | 1 MB | 98% |
| 8192 | 256 MB | 2 MB | 99% |

*Per attention layer, per batch item*

### Usage

Flash attention is typically auto-enabled when the package is installed:

```python
from transformers import AutoModelForCausalLM

# Flash attention auto-enabled if available
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    torch_dtype="bfloat16",
    attn_implementation="flash_attention_2",  # Explicit
)
```

### Checking Flash Attention

```python
import torch

# Check if flash attention is available
print(f"Flash Attention available: {torch.backends.cuda.flash_sdp_enabled()}")

# Check model's attention implementation
print(f"Attention impl: {model.config._attn_implementation}")
```

---

## Mixed Precision Training

### BF16 (Recommended for Modern GPUs)

```python
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    bf16=True,  # Use BF16 precision
    num_epochs=3,
    learning_rate=2e-4,
)
```

### FP16 (Older GPUs)

```python
result = lora_sft(
    ...,
    fp16=True,  # Use FP16 precision
)
```

### Precision Comparison

| Precision | Memory | Speed | Stability | Hardware |
|-----------|--------|-------|-----------|----------|
| FP32 | 1x | 1x | Best | Any |
| BF16 | 0.5x | ~2x | Good | Ampere+ (A100, H100) |
| FP16 | 0.5x | ~2x | May overflow | Volta+ |
| FP8 | 0.25x | ~3x | Requires tuning | H100+ |

---

## Sample Packing

Pack multiple short sequences into single training examples to maximize GPU utilization.

### Without Packing

```
Sequence 1: [tokens...][PAD][PAD][PAD][PAD]  # 50% utilization
Sequence 2: [tokens...][PAD][PAD]            # 75% utilization
Sequence 3: [tokens...][PAD][PAD][PAD]       # 62% utilization
```

### With Packing

```
Packed: [seq1 tokens][seq2 tokens][seq3 tokens]  # 100% utilization
```

### Usage

```python
from training_hub import lora_sft

result = lora_sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=16,
    lora_alpha=32,
    sample_packing=True,  # Enable packing
    num_epochs=3,
    learning_rate=2e-4,
)
```

### When to Use

- Short sequences (avg length << max_seq_len)
- Large datasets
- Instruction tuning data

### Caution

- May affect loss masking if not handled properly
- Some datasets shouldn't be packed (long-form generation)

---

## DeepSpeed Integration

For extreme scale training beyond what DDP provides.

### ZeRO Stages

| Stage | Shards | Memory Reduction | Communication |
|-------|--------|------------------|---------------|
| ZeRO-1 | Optimizer states | ~4x | Low |
| ZeRO-2 | + Gradients | ~8x | Medium |
| ZeRO-3 | + Parameters | ~Nx (N=GPUs) | High |

### DeepSpeed Config

```json
{
  "bf16": {"enabled": true},
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {"device": "none"},
    "contiguous_gradients": true,
    "overlap_comm": true
  },
  "gradient_accumulation_steps": "auto",
  "gradient_clipping": 1.0,
  "train_batch_size": "auto",
  "train_micro_batch_size_per_gpu": "auto"
}
```

### When to Use DeepSpeed

- Model doesn't fit in single GPU memory even with LoRA
- Need ZeRO-3 for parameter sharding
- CPU offloading required

---

## FSDP (Fully Sharded Data Parallel)

PyTorch-native alternative to DeepSpeed ZeRO-3.

### Sharding Strategies

| Strategy | Description | Memory | Speed |
|----------|-------------|--------|-------|
| FULL_SHARD | Shard all | Lowest | Slowest |
| SHARD_GRAD_OP | Shard gradients + optimizer | Medium | Medium |
| NO_SHARD | No sharding (DDP) | Highest | Fastest |

### Basic FSDP Setup

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import ShardingStrategy

model = FSDP(
    model,
    sharding_strategy=ShardingStrategy.FULL_SHARD,
    cpu_offload=None,
    auto_wrap_policy=transformer_auto_wrap_policy,
)
```

### When to Use FSDP vs DeepSpeed

| Scenario | Recommendation |
|----------|----------------|
| PyTorch ecosystem integration | FSDP |
| Proven large-scale training | DeepSpeed |
| CPU offloading needed | DeepSpeed ZeRO-Offload |
| Simpler configuration | FSDP |

---

## CPU Offloading

Move optimizer states or parameters to CPU when GPU memory is insufficient.

### Optimizer Offloading

```json
{
  "zero_optimization": {
    "stage": 2,
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    }
  }
}
```

### Parameter Offloading (ZeRO-3)

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_param": {
      "device": "cpu",
      "pin_memory": true
    },
    "offload_optimizer": {
      "device": "cpu",
      "pin_memory": true
    }
  }
}
```

### Trade-offs

| Offload Type | Memory Savings | Speed Impact |
|--------------|----------------|--------------|
| Optimizer only | ~60% | -10-20% |
| Params + Optimizer | ~90% | -50-70% |

---

## Combining Techniques

### Memory-Constrained (RTX 4090, 24GB)

```python
# LoRA + QLoRA + Flash Attention
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    load_in_4bit=True,  # QLoRA
    lora_r=32,
    lora_alpha=64,
    bf16=True,
    sample_packing=True,
    num_epochs=2,
    learning_rate=1e-4,
    effective_batch_size=4,
    micro_batch_size=1,
)
```

### Balanced (A100 80GB)

```python
# LoRA + Flash Attention + Sample Packing
from training_hub import lora_sft

result = lora_sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./outputs",
    lora_r=64,
    lora_alpha=128,
    bf16=True,
    sample_packing=True,
    num_epochs=3,
    learning_rate=2e-4,
    effective_batch_size=16,
    micro_batch_size=2,
)
```

### Maximum Scale (8×H100)

```python
# Full SFT with gradient checkpointing
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=2,
    effective_batch_size=128,
    learning_rate=1e-5,
    max_seq_len=8192,
    max_tokens_per_gpu=60000,
    nproc_per_node=8,
)
```

---

## Optimization Decision Tree

```
Start
│
├─ Does model fit in GPU memory?
│  │
│  ├─ YES → Use standard training
│  │
│  └─ NO → Can you use multiple GPUs?
│          │
│          ├─ YES → Use DDP/FSDP
│          │
│          └─ NO → Use LoRA
│                  │
│                  ├─ Still OOM? → Add QLoRA (4-bit)
│                  │
│                  ├─ Still OOM? → Enable gradient checkpointing
│                  │
│                  └─ Still OOM? → Reduce batch size / seq length
```

## Memory Estimation Formula

```
Total Memory ≈ Model + Optimizer + Gradients + Activations

Model (bf16):       params × 2 bytes
Optimizer (Adam):   params × 8 bytes (2 states × 4 bytes)
Gradients (bf16):   params × 2 bytes
Activations:        varies by batch_size × seq_len

With gradient checkpointing: Activations × 0.35
With flash attention: Attention activations × 0.03
With LoRA: Only LoRA params need optimizer/gradients
With QLoRA: Model × 0.5 bytes (4-bit)
```

Use `scripts/estimate_memory.py` for detailed estimates.
