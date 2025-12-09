# Troubleshooting

Common issues and solutions for training-hub.

## Memory Issues

### CUDA Out of Memory

**Symptoms:** `RuntimeError: CUDA out of memory` or `torch.cuda.OutOfMemoryError`

**Solutions:**

1. Reduce `max_tokens_per_gpu`:
```python
result = sft(..., max_tokens_per_gpu=30000)  # Lower from default
```

2. Use LoRA instead of full fine-tuning:
```python
from training_hub import lora_sft
result = lora_sft(..., lora_r=16)
```

3. Enable QLoRA (4-bit quantization):
```python
result = lora_sft(..., load_in_4bit=True)
```

4. Reduce `effective_batch_size` or `max_seq_len`

5. Use smaller model or fewer GPUs

### Slow Training / Low GPU Utilization

**Solutions:**

1. Increase `max_tokens_per_gpu` (if memory allows)
2. Enable optimizations for LoRA:
```python
result = lora_sft(..., bf16=True, sample_packing=True)
```
3. Check if data loading is bottleneck (use faster storage)

## Dataset Issues

### Invalid JSONL Format

**Symptoms:** `JSONDecodeError` or parsing failures

**Solutions:**

1. Validate dataset first:
```bash
python scripts/validate_dataset.py ./data.jsonl
```

2. Check for:
   - One JSON object per line (no multi-line JSON)
   - No trailing commas
   - Proper quote escaping
   - UTF-8 encoding

### Missing Required Fields

**Symptoms:** `KeyError: 'messages'` or similar

**Check:**
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

Required structure:
- Top-level `messages` array
- Each message has `role` and `content`
- Valid roles: `system`, `user`, `assistant`, `pretraining`

### Empty Dataset

**Symptoms:** Training completes instantly or no loss reported

**Check:**
```bash
wc -l data.jsonl  # Count lines
head -5 data.jsonl  # View first entries
```

## Training Issues

### Loss is NaN or Inf

**Causes:** Learning rate too high, data issues, numerical instability

**Solutions:**

1. Lower learning rate:
```python
# SFT: try 1e-5 or 1e-6 instead of 2e-5
result = sft(..., learning_rate=1e-5)

# LoRA: try 1e-4 instead of 2e-4
result = lora_sft(..., learning_rate=1e-4)
```

2. Check for empty or malformed samples in data

3. Enable gradient clipping (if supported)

### Training Diverges / Loss Increases

**Solutions:**

1. Lower learning rate
2. Increase `effective_batch_size` for more stable gradients
3. Check data quality - remove outliers or very long sequences

### No Improvement / Underfitting

**Solutions:**

1. Increase `num_epochs`
2. Increase learning rate slightly
3. For LoRA: increase `lora_r` (rank)
4. For OSFT: increase `unfreeze_rank_ratio`
5. Check that data is diverse and high quality

## LoRA-Specific Issues

### Multi-GPU Training Fails

**Symptom:** Hangs or crashes when using multiple GPUs

**Solution:** LoRA requires explicit torchrun launch:
```bash
torchrun --nproc-per-node=4 training_script.py
```

### Adapter Not Saving

**Check:**
- `ckpt_output_dir` is writable
- Sufficient disk space
- Training completed without errors

## Distributed Training Issues

### Connection Timeout

**Symptoms:** Workers can't connect to master

**Solutions:**

1. Check firewall allows rendezvous port (default 29500):
```bash
# On master
firewall-cmd --add-port=29500/tcp --permanent
firewall-cmd --reload
```

2. Verify network connectivity:
```bash
# From worker
ping master_ip
nc -zv master_ip 29500
```

3. Use correct endpoint format:
   - Master: `rdzv_endpoint="0.0.0.0:29500"`
   - Workers: `rdzv_endpoint="master_ip:29500"`

### NCCL Errors

**Symptoms:** `NCCL error` or collective operation failures

**Solutions:**

1. Ensure consistent CUDA/NCCL versions across nodes
2. Set NCCL environment variables:
```bash
export NCCL_DEBUG=INFO
export NCCL_IB_DISABLE=1  # If InfiniBand issues
```

### Rank/World Size Mismatch

**Check:**
- Each node has unique `node_rank` (0 to nnodes-1)
- All nodes use same `nnodes` value
- All nodes use same `rdzv_id`

## Model Loading Issues

### Model Not Found

**Symptoms:** `OSError` or `HTTPError` when loading model

**Solutions:**

1. Check model name is correct (case-sensitive):
```python
# Correct
model_path="Qwen/Qwen2.5-7B-Instruct"
# Wrong
model_path="qwen/qwen2.5-7b-instruct"
```

2. For gated models, ensure you're logged in:
```bash
huggingface-cli login
```

3. For local models, use absolute path

### Tokenizer Mismatch

**Symptoms:** Unexpected tokens or encoding errors

**Solution:** Ensure tokenizer matches model:
```python
# Model and tokenizer should come from same source
model_path="Qwen/Qwen2.5-7B-Instruct"  # Includes tokenizer
```

## Getting Help

1. Check training-hub documentation: https://github.com/Red-Hat-AI-Innovation-Team/training_hub
2. Search existing issues on GitHub
3. Open new issue with:
   - Training Hub version
   - Full error traceback
   - Minimal reproduction script
   - Hardware/software environment
