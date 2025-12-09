# Datacenter Scale Training

Guide for deploying training-hub at enterprise scale: multi-node clusters, job schedulers, and container orchestration.

## Scale Overview

| Scale | GPUs | Use Case | Infrastructure |
|-------|------|----------|----------------|
| Single Node | 1-8 | Development, small models | Workstation/DGX |
| Small Cluster | 16-64 | Production 70B training | Slurm/K8s |
| Large Cluster | 64-256+ | Frontier models, fast iteration | Slurm/K8s + high-speed fabric |

---

## Multi-Node with Training Hub

### Basic Multi-Node Setup

Training Hub handles distributed training through PyTorch's distributed launcher.

**2-Node Example (16 GPUs total):**

```python
# node0.py - Master node
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="/shared/data/training.jsonl",
    ckpt_output_dir="/shared/checkpoints",
    num_epochs=2,
    effective_batch_size=128,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=60000,
    # Distributed config
    nnodes=2,
    node_rank=0,
    nproc_per_node=8,
    rdzv_endpoint="0.0.0.0:29500",
    rdzv_id="train_70b_001",
)
```

```python
# node1.py - Worker node
from training_hub import sft

result = sft(
    model_path="meta-llama/Llama-3.1-70B-Instruct",
    data_path="/shared/data/training.jsonl",
    ckpt_output_dir="/shared/checkpoints",
    num_epochs=2,
    effective_batch_size=128,
    learning_rate=1e-5,
    max_seq_len=4096,
    max_tokens_per_gpu=60000,
    # Distributed config
    nnodes=2,
    node_rank=1,  # Different rank
    nproc_per_node=8,
    rdzv_endpoint="10.0.0.1:29500",  # Master IP
    rdzv_id="train_70b_001",
)
```

---

## Slurm Integration

### Basic Slurm Job

```bash
#!/bin/bash
#SBATCH --job-name=training-hub-70b
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=64
#SBATCH --mem=512G
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err

# Load modules
module load cuda/12.4
module load python/3.11

# Get master node info
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29500

# Export for all nodes
export MASTER_ADDR MASTER_PORT
export WORLD_SIZE=$((SLURM_NNODES * 8))

# Run training
srun python train_distributed.py \
    --nnodes=$SLURM_NNODES \
    --node_rank=$SLURM_NODEID \
    --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT
```

### Training Script for Slurm

```python
# train_distributed.py
import argparse
import os
from training_hub import sft

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nnodes", type=int, required=True)
    parser.add_argument("--node_rank", type=int, required=True)
    parser.add_argument("--nproc_per_node", type=int, default=8)
    parser.add_argument("--master_addr", type=str, required=True)
    parser.add_argument("--master_port", type=int, default=29500)
    args = parser.parse_args()

    result = sft(
        model_path="meta-llama/Llama-3.1-70B-Instruct",
        data_path="/lustre/data/training.jsonl",
        ckpt_output_dir="/lustre/checkpoints",
        num_epochs=2,
        effective_batch_size=args.nnodes * args.nproc_per_node * 8,
        learning_rate=1e-5,
        max_seq_len=4096,
        max_tokens_per_gpu=60000,
        nnodes=args.nnodes,
        node_rank=args.node_rank,
        nproc_per_node=args.nproc_per_node,
        rdzv_endpoint=f"{args.master_addr}:{args.master_port}",
        rdzv_id=os.environ.get("SLURM_JOB_ID", "default"),
    )

if __name__ == "__main__":
    main()
```

### Large Scale Slurm (64 GPUs)

```bash
#!/bin/bash
#SBATCH --job-name=training-hub-large
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=96
#SBATCH --mem=1024G
#SBATCH --time=48:00:00
#SBATCH --partition=gpu-large
#SBATCH --exclusive

# Environment
module load cuda/12.4 nccl/2.20 python/3.11
source /opt/venv/training-hub/bin/activate

# Network optimization
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=5
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=ib0

# Master coordination
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_ADDR MASTER_PORT=29500

# Run with srun
srun --kill-on-bad-exit=1 python train_distributed.py \
    --nnodes=$SLURM_NNODES \
    --node_rank=\$SLURM_NODEID \
    --nproc_per_node=8 \
    --master_addr=$MASTER_ADDR
```

---

## Kubernetes / OpenShift

### PyTorchJob (Kubeflow Training Operator)

```yaml
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: training-hub-70b
  namespace: ml-training
spec:
  pytorchReplicaSpecs:
    Master:
      replicas: 1
      restartPolicy: OnFailure
      template:
        spec:
          containers:
          - name: pytorch
            image: registry.example.com/training-hub:latest
            command:
            - python
            - train.py
            - --model_path=meta-llama/Llama-3.1-70B-Instruct
            - --data_path=/data/training.jsonl
            - --ckpt_output_dir=/checkpoints
            resources:
              limits:
                nvidia.com/gpu: 8
                memory: 512Gi
                cpu: 64
            volumeMounts:
            - name: data
              mountPath: /data
            - name: checkpoints
              mountPath: /checkpoints
            - name: shm
              mountPath: /dev/shm
          volumes:
          - name: data
            persistentVolumeClaim:
              claimName: training-data-pvc
          - name: checkpoints
            persistentVolumeClaim:
              claimName: checkpoints-pvc
          - name: shm
            emptyDir:
              medium: Memory
              sizeLimit: 64Gi
          nodeSelector:
            nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3

    Worker:
      replicas: 3  # Total 4 nodes = 32 GPUs
      restartPolicy: OnFailure
      template:
        spec:
          containers:
          - name: pytorch
            image: registry.example.com/training-hub:latest
            command:
            - python
            - train.py
            resources:
              limits:
                nvidia.com/gpu: 8
                memory: 512Gi
                cpu: 64
            volumeMounts:
            - name: data
              mountPath: /data
            - name: checkpoints
              mountPath: /checkpoints
            - name: shm
              mountPath: /dev/shm
          volumes:
          - name: data
            persistentVolumeClaim:
              claimName: training-data-pvc
          - name: checkpoints
            persistentVolumeClaim:
              claimName: checkpoints-pvc
          - name: shm
            emptyDir:
              medium: Memory
              sizeLimit: 64Gi
          nodeSelector:
            nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3
```

### OpenShift with GPU Operator

```yaml
apiVersion: kubeflow.org/v1
kind: PyTorchJob
metadata:
  name: training-hub-ocp
  namespace: ml-training
spec:
  pytorchReplicaSpecs:
    Master:
      replicas: 1
      template:
        spec:
          securityContext:
            runAsNonRoot: true
          containers:
          - name: pytorch
            image: image-registry.openshift-image-registry.svc:5000/ml-training/training-hub:latest
            securityContext:
              allowPrivilegeEscalation: false
              capabilities:
                drop: ["ALL"]
            resources:
              limits:
                nvidia.com/gpu: 8
            env:
            - name: NCCL_DEBUG
              value: "INFO"
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef:
                  name: huggingface-secret
                  key: token
```

---

## Network Configuration

### InfiniBand Optimization

```bash
# Check IB status
ibstat
ibv_devinfo

# NCCL environment for IB
export NCCL_IB_DISABLE=0
export NCCL_IB_HCA=mlx5_0:1
export NCCL_IB_GID_INDEX=3
export NCCL_NET_GDR_LEVEL=5  # GPU Direct RDMA
export NCCL_IB_QPS_PER_CONNECTION=4
```

### RoCE (RDMA over Converged Ethernet)

```bash
# For RoCE networks
export NCCL_IB_DISABLE=0
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_GID_INDEX=3
export NCCL_SOCKET_IFNAME=eth0
```

### TCP Fallback

```bash
# When RDMA unavailable
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=eth0
export NCCL_SOCKET_NTHREADS=4
export NCCL_NSOCKS_PERTHREAD=4
```

---

## Shared Storage

### Requirements

| Scale | Min Bandwidth | Recommended |
|-------|--------------|-------------|
| 8 GPUs | 10 GB/s | NVMe, local SSD |
| 64 GPUs | 50 GB/s | Lustre, GPFS, WekaFS |
| 256+ GPUs | 100+ GB/s | Parallel FS with SSD tier |

### Lustre Configuration

```bash
# Mount Lustre filesystem
mount -t lustre mds.example.com:/scratch /lustre

# Optimize striping for large files (checkpoints)
lfs setstripe -c -1 -S 4M /lustre/checkpoints

# Verify
lfs getstripe /lustre/checkpoints
```

### Data Staging

```bash
# Stage data to local NVMe before training
#!/bin/bash
LOCAL_DATA=/local/nvme/data
SHARED_DATA=/lustre/datasets

# Copy to local storage on each node
rsync -av $SHARED_DATA/ $LOCAL_DATA/

# Use local path in training
python train.py --data_path=$LOCAL_DATA/training.jsonl
```

---

## Scaling Recommendations

### Batch Size Scaling

```
effective_batch_size = num_nodes × gpus_per_node × micro_batch_size × gradient_accumulation
```

| GPUs | Recommended Batch Size | Learning Rate |
|------|----------------------|---------------|
| 8 | 32-64 | 1e-5 |
| 32 | 128-256 | 2e-5 |
| 64 | 256-512 | 3e-5 |
| 128+ | 512-1024 | 4e-5 (with warmup) |

### Learning Rate Scaling

Use linear scaling with warmup:

```python
# Scale LR with batch size
base_lr = 1e-5
base_batch = 32
actual_batch = 256

scaled_lr = base_lr * (actual_batch / base_batch)
# = 1e-5 * 8 = 8e-5

# Add warmup for stability
warmup_steps = 100  # or 5-10% of total steps
```

---

## Monitoring at Scale

### NCCL Debug

```bash
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=ALL
```

### GPU Utilization

```bash
# Watch all GPUs across nodes (requires pdsh)
pdsh -w node[0-7] "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -l 5"
```

### Prometheus Metrics

Deploy DCGM exporter for GPU metrics:

```yaml
# dcgm-exporter daemonset
apiVersion: apps/v1
kind: DaemonSet
metadata:
  name: dcgm-exporter
spec:
  selector:
    matchLabels:
      app: dcgm-exporter
  template:
    spec:
      containers:
      - name: dcgm-exporter
        image: nvidia/dcgm-exporter:3.1.7-3.1.4-ubuntu20.04
        ports:
        - containerPort: 9400
```

---

## Troubleshooting Scale Issues

### Slow Startup

**Symptom:** Workers take long to connect

**Solutions:**
1. Increase rendezvous timeout
2. Check network connectivity between all nodes
3. Verify firewall allows port 29500

### NCCL Timeout

**Symptom:** `NCCL timeout` after training starts

**Solutions:**
```bash
# Increase timeout (default 30 min)
export NCCL_TIMEOUT=3600  # 1 hour

# Debug
export NCCL_DEBUG=INFO
```

### Uneven GPU Memory

**Symptom:** Some GPUs OOM while others have headroom

**Solutions:**
1. Check data distribution is balanced
2. Verify model sharding is correct
3. Reduce `max_tokens_per_gpu` on constrained nodes

### Checkpoint Failures

**Symptom:** Checkpoint save hangs or fails

**Solutions:**
1. Ensure shared filesystem is mounted on all nodes
2. Check disk space and quotas
3. Use local NVMe for temp checkpoints, sync to shared storage
