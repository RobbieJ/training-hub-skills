# Distributed Training

Training Hub supports single-GPU, multi-GPU, and multi-node configurations.

## Single-GPU (Default)

No special configuration needed:

```python
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3
)
```

## Multi-GPU (Single Node)

Add `nproc_per_node` to use multiple GPUs on one machine:

```python
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=32,
    nproc_per_node=4  # Use 4 GPUs
)
```

Training Hub uses PyTorch Distributed Data Parallel (DDP):
- Data sharded across GPUs
- Gradients synchronized automatically
- No manual torchrun needed (except LoRA)

### LoRA Exception

LoRA requires explicit torchrun launch:

```bash
torchrun --nproc-per-node=4 training_script.py
```

## Multi-Node Training

Distribute training across multiple machines.

### Parameters

| Parameter | Description |
|-----------|-------------|
| `nnodes` | Total number of machines |
| `node_rank` | This machine's ID (0 to nnodes-1) |
| `nproc_per_node` | GPUs per machine |
| `rdzv_endpoint` | Coordination address |
| `rdzv_id` | Unique job identifier (optional) |

### Master Node (rank 0)

```python
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=64,
    # Distributed config
    nnodes=2,
    node_rank=0,
    nproc_per_node=4,
    rdzv_endpoint="0.0.0.0:29500",  # Listen on all interfaces
    rdzv_id="training_job_1"
)
```

### Worker Nodes (rank > 0)

```python
from training_hub import sft

result = sft(
    model_path="Qwen/Qwen2.5-7B-Instruct",
    data_path="./training_data.jsonl",
    ckpt_output_dir="./checkpoints",
    num_epochs=3,
    effective_batch_size=64,
    # Distributed config
    nnodes=2,
    node_rank=1,  # Different for each worker
    nproc_per_node=4,
    rdzv_endpoint="master_ip:29500",  # Master's IP
    rdzv_id="training_job_1"  # Must match master
)
```

### Network Requirements

1. All nodes must have network access to each other
2. Port 29500 (or chosen port) must be open
3. Data path must be accessible from all nodes (shared storage or replicated)
4. Model must be accessible from all nodes

### Example: 2-Node Setup with 8 GPUs Each

**Node 0 (master, IP: 10.0.0.1):**
```python
result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="/shared/training_data.jsonl",
    ckpt_output_dir="/shared/checkpoints",
    num_epochs=2,
    effective_batch_size=128,
    nnodes=2,
    node_rank=0,
    nproc_per_node=8,
    rdzv_endpoint="0.0.0.0:29500"
)
```

**Node 1 (worker):**
```python
result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="/shared/training_data.jsonl",
    ckpt_output_dir="/shared/checkpoints",
    num_epochs=2,
    effective_batch_size=128,
    nnodes=2,
    node_rank=1,
    nproc_per_node=8,
    rdzv_endpoint="10.0.0.1:29500"
)
```

## Batch Size Calculation

`effective_batch_size` is the total across all GPUs:

```
gradient_accumulation_steps = effective_batch_size / (nproc_per_node * nnodes * micro_batch_size)
```

For memory-constrained setups, reduce `max_tokens_per_gpu` and let the framework calculate accumulation steps.

## OSFT Distributed

Same parameters work for OSFT:

```python
from training_hub import osft

result = osft(
    model_path="meta-llama/Llama-3.1-8B-Instruct",
    data_path="./domain_data.jsonl",
    ckpt_output_dir="./checkpoints",
    unfreeze_rank_ratio=0.25,
    effective_batch_size=32,
    nproc_per_node=4
)
```

## Troubleshooting Distributed Training

**Connection timeout:** Check network connectivity and firewall rules for the rendezvous port

**NCCL errors:** Ensure all nodes have compatible CUDA/NCCL versions

**Data not found:** Verify shared storage is mounted on all nodes

**Rank mismatch:** Each node must have unique `node_rank` from 0 to nnodes-1

**OOM on some GPUs:** Reduce `max_tokens_per_gpu` or `effective_batch_size`
