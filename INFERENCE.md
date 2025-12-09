# Model Inference & Serving

Deploy fine-tuned models with vLLM for high-performance inference.

## Quick Start

```bash
# Install vLLM
pip install vllm

# Serve your fine-tuned model
vllm serve ./checkpoints/final --port 8000

# Test with curl
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "./checkpoints/final", "messages": [{"role": "user", "content": "Hello!"}]}'
```

---

## vLLM Installation

```bash
# Basic installation
pip install vllm

# With specific CUDA version
pip install vllm --extra-index-url https://download.pytorch.org/whl/cu121

# From source (latest features)
pip install git+https://github.com/vllm-project/vllm.git
```

---

## Serving Fine-Tuned Models

### Basic Server

```bash
# Serve checkpoint
vllm serve ./checkpoints/final \
  --port 8000 \
  --host 0.0.0.0
```

### Production Configuration

```bash
vllm serve ./checkpoints/final \
  --port 8000 \
  --host 0.0.0.0 \
  --tensor-parallel-size 1 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --enable-chunked-prefill \
  --max-num-seqs 256
```

### Multi-GPU Serving

```bash
# 4-GPU tensor parallel
vllm serve ./checkpoints/final \
  --port 8000 \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85
```

---

## LoRA Adapter Serving

Serve base model with LoRA adapters for efficient multi-tenant deployments.

### Single Adapter

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --port 8000 \
  --enable-lora \
  --lora-modules my-adapter=./outputs/adapter
```

### Multiple Adapters

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --port 8000 \
  --enable-lora \
  --lora-modules \
    customer-support=./adapters/support \
    code-assistant=./adapters/code \
    medical-qa=./adapters/medical \
  --max-loras 3
```

### Using Adapters in Requests

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")

# Use specific adapter
response = client.chat.completions.create(
    model="customer-support",  # Adapter name
    messages=[{"role": "user", "content": "How do I reset my password?"}]
)

# Use different adapter
response = client.chat.completions.create(
    model="code-assistant",
    messages=[{"role": "user", "content": "Write a Python function to sort a list"}]
)
```

---

## Client Usage

### OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="none"  # vLLM doesn't require auth by default
)

# Chat completion
response = client.chat.completions.create(
    model="./checkpoints/final",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "What is machine learning?"}
    ],
    temperature=0.7,
    max_tokens=512,
)

print(response.choices[0].message.content)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="./checkpoints/final",
    messages=[{"role": "user", "content": "Explain neural networks"}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

### Batch Processing

```python
import asyncio
from openai import AsyncOpenAI

async def process_batch(prompts: list[str]) -> list[str]:
    client = AsyncOpenAI(base_url="http://localhost:8000/v1", api_key="none")

    async def get_response(prompt: str) -> str:
        response = await client.chat.completions.create(
            model="./checkpoints/final",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=256,
        )
        return response.choices[0].message.content

    tasks = [get_response(p) for p in prompts]
    return await asyncio.gather(*tasks)

# Usage
prompts = ["Question 1", "Question 2", "Question 3"]
results = asyncio.run(process_batch(prompts))
```

### curl Examples

```bash
# Chat completion
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./checkpoints/final",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.7,
    "max_tokens": 100
  }'

# Streaming
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./checkpoints/final",
    "messages": [{"role": "user", "content": "Tell me a story"}],
    "stream": true
  }'

# Text completion (non-chat)
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./checkpoints/final",
    "prompt": "The meaning of life is",
    "max_tokens": 50
  }'
```

---

## Hardware-Specific Configurations

### RTX 5090 (32GB)

```bash
vllm serve ./checkpoints/final \
  --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.9 \
  --enforce-eager  # More stable on consumer GPUs
```

### DGX Spark (128GB)

```bash
vllm serve meta-llama/Llama-3.1-70B-Instruct \
  --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85
```

### H100 (80GB)

```bash
vllm serve ./checkpoints/final \
  --port 8000 \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --enable-chunked-prefill \
  --enable-prefix-caching
```

### 8×H100 (Large Models)

```bash
vllm serve meta-llama/Llama-3.1-70B-Instruct \
  --port 8000 \
  --tensor-parallel-size 8 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --enable-chunked-prefill
```

---

## Quantization for Inference

### AWQ Quantization

```bash
# Quantize model (requires autoawq)
pip install autoawq

# Serve quantized model
vllm serve ./checkpoints/final-awq \
  --port 8000 \
  --quantization awq \
  --max-model-len 4096
```

### GPTQ Quantization

```bash
vllm serve ./checkpoints/final-gptq \
  --port 8000 \
  --quantization gptq \
  --max-model-len 4096
```

### FP8 on H100/H200

```bash
vllm serve ./checkpoints/final \
  --port 8000 \
  --dtype float16 \
  --kv-cache-dtype fp8 \
  --max-model-len 8192
```

---

## Production Deployment

### Docker

```dockerfile
FROM vllm/vllm-openai:latest

COPY ./checkpoints/final /model

ENV MODEL_PATH=/model
ENV PORT=8000

CMD ["python", "-m", "vllm.entrypoints.openai.api_server", \
     "--model", "/model", \
     "--port", "8000", \
     "--host", "0.0.0.0"]
```

```bash
docker build -t my-model-server .
docker run --gpus all -p 8000:8000 my-model-server
```

### Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-inference
spec:
  replicas: 1
  selector:
    matchLabels:
      app: vllm-inference
  template:
    metadata:
      labels:
        app: vllm-inference
    spec:
      containers:
      - name: vllm
        image: vllm/vllm-openai:latest
        command:
        - python
        - -m
        - vllm.entrypoints.openai.api_server
        - --model
        - /model
        - --port
        - "8000"
        - --tensor-parallel-size
        - "1"
        ports:
        - containerPort: 8000
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: 64Gi
        volumeMounts:
        - name: model-storage
          mountPath: /model
      volumes:
      - name: model-storage
        persistentVolumeClaim:
          claimName: model-pvc
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-service
spec:
  selector:
    app: vllm-inference
  ports:
  - port: 8000
    targetPort: 8000
  type: ClusterIP
```

### Load Balancing Multiple Replicas

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-inference
spec:
  replicas: 4  # 4 inference replicas
  # ... rest of deployment
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-lb
spec:
  selector:
    app: vllm-inference
  ports:
  - port: 8000
  type: LoadBalancer
```

---

## Performance Tuning

### Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--gpu-memory-utilization` | 0.9 | GPU memory to use (0-1) |
| `--max-model-len` | Model default | Max sequence length |
| `--max-num-seqs` | 256 | Max concurrent sequences |
| `--enable-chunked-prefill` | False | Better long-context handling |
| `--enable-prefix-caching` | False | Cache common prefixes |

### Throughput Optimization

```bash
# High throughput configuration
vllm serve ./checkpoints/final \
  --port 8000 \
  --max-num-seqs 512 \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --gpu-memory-utilization 0.95
```

### Latency Optimization

```bash
# Low latency configuration
vllm serve ./checkpoints/final \
  --port 8000 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 4096
```

---

## Monitoring

### Prometheus Metrics

```bash
# Enable metrics endpoint
vllm serve ./checkpoints/final \
  --port 8000 \
  --disable-log-requests \
  --uvicorn-log-level warning
```

Metrics available at `http://localhost:8000/metrics`:
- `vllm:num_requests_running`
- `vllm:num_requests_waiting`
- `vllm:gpu_cache_usage_perc`
- `vllm:avg_generation_throughput_toks_per_s`

### Health Check

```bash
curl http://localhost:8000/health
# Returns: {"status": "healthy"}
```

---

## Merging LoRA Adapters

Before serving, you can merge LoRA adapters into the base model for simpler deployment:

```python
# merge_lora.py
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.1-8B-Instruct",
    torch_dtype="auto",
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")

# Load and merge LoRA
model = PeftModel.from_pretrained(base_model, "./outputs/adapter")
merged_model = model.merge_and_unload()

# Save merged model
merged_model.save_pretrained("./checkpoints/merged")
tokenizer.save_pretrained("./checkpoints/merged")
```

Then serve the merged model normally:

```bash
vllm serve ./checkpoints/merged --port 8000
```
