# End-to-End Distributed Fine-Tuning Pipeline

Automated fine-tuning, data ingestion, vector indexing, evaluation, and model registry promotion/rollback pipeline built on Ray, PyTorch DDP/FSDP, LoRA/QLoRA, MinIO/S3, Qdrant, and pgvector.

---

## Architecture

```mermaid
flowchart TB
    DATA["Raw Instruction Corpus"] --> INGEST["stream_ingest.py\nSHA-256 Dedup & Sharding"]
    INGEST --> MINIO["MinIO S3 (:9000)\ndatasets / checkpoints / registry"]
    INGEST --> VEC["vector_indexer.py\nQdrant (:6333) & pgvector (:5432)"]
    MINIO --> KUBERAY["KubeRay Operator & RayCluster"]
    KUBERAY --> TRAIN["ray_train_job.py\nPyTorch FSDP (ZeRO-3) + LoRA"]
    TRAIN --> GATE["model_eval_gate.py\nLoss, Perplexity, Safety, Regression"]
    GATE -->|"Pass"| PROD["promotion_rollback.py\nPromote to PRODUCTION"]
    GATE -->|"Fail"| ROLL["Reject / Instant Rollback"]
    PROD --> SERVE["ray_serve_app.py\nRay Serve LoRA Multiplexer"]
```

---

## Repository Structure

```
distributed-finetuning-pipeline/
├── docs/
│   ├── architecture.md                     # End-to-end orchestration & component contracts
│   ├── fsdp-and-lora-mechanics.md          # FSDP2 DTensor/MixedPrecision, MXFP8 & LoRA/QLoRA math
│   ├── post-training-and-3d-parallelism.md # TorchTitan N-D mesh, FlexAttention, VeRL/GRPO/RLVR
│   └── registry-and-rollback.md            # Registry state machine, Sigstore OMS, atomic rollback
├── ray/
│   ├── kuberay-values.yaml                 # KubeRay v1.2+ operator Helm values with ServiceMonitor
│   ├── ray-cluster-local.yaml              # Local Kind CPU RayCluster (1 head + 2 workers, /dev/shm)
│   ├── ray-cluster-gpu.yaml                # Autoscaling GPU RayCluster (NCCL, /dev/shm Plasma, Ray Train v2)
│   ├── ray-job-finetune.yaml               # KubeRay RayJob CRD running pipeline/orchestrator.py
│   └── ray-serve-lora.yaml                 # RayService CRD serving SHA-256/OMS verified LoRA adapters
├── storage/
│   ├── minio-deployment.yaml               # MinIO server + bucket init Job (datasets, checkpoints, model-registry)
│   ├── qdrant-deployment.yaml              # Qdrant StatefulSet with HNSW m=16, ef_construct=128
│   └── pgvector-deployment.yaml            # PostgreSQL 16 + pgvector StatefulSet with HNSW index
├── ingestion/
│   ├── sample_dataset.py                   # Synthetic ShareGPT/Alpaca JSONL corpus generator
│   ├── stream_ingest.py                    # SHA-256 / MinHash-LSH dedup, chat normalization, sharding & S3 upload
│   ├── fuzzy_dedup.py                      # 64-perm MinHash/LSH dedup & n-gram eval decontamination
│   ├── sequence_packer.py                  # FlashAttention cu_seqlens & FlexAttention doc-mask bin-packer
│   └── vector_indexer.py                   # 384-dim L2 embedding + Qdrant REST batch upserter
├── pipeline/
│   ├── config.py                           # Pydantic LoRA, FSDP2, N-D Parallelism, GRPO & EvalThresholds
│   ├── ddp_fsdp_trainer.py                 # PyTorch FSDP2 (fully_shard/DTensor) planner & local LoRA trainer
│   ├── grpo_rlvr.py                        # VeRL-style GRPO group advantages, KL surrogate & RLVR verifiers
│   ├── memory_estimator.py                 # DDP / ZeRO-1/2/3 / CP / FP8 / MXFP8 / LoRA / QLoRA VRAM estimator
│   ├── ray_train_job.py                    # Ray Train v2 TorchTrainer entrypoint
│   ├── ray_serve_app.py                    # Ray Serve active manifest inference adapter with integrity check
│   └── orchestrator.py                     # Full E2E runner: ingest -> train -> gate -> sign -> promote/rollback
├── registry/
│   ├── storage_backend.py                  # Atomic manifest store with SHA-256 + OMS provenance & audit log
│   ├── model_signing.py                    # OpenSSF Model Signing (OMS) / Sigstore v0.3 bundle & SafeTensors guard
│   ├── s3_artifact_sync.py                 # S3/MinIO artifact upload/download with SHA-256 integrity
│   ├── model_eval_gate.py                  # Loss, perplexity, safety, RLVR, latency & regression delta gate
│   └── promotion_rollback.py               # Registry CLI (register, promote, rollback, status)
├── tests/
│   ├── test_pipeline_e2e.py                # Full train -> promote -> promote v2 -> rollback -> reject v3
│   ├── test_ray_serve.py                   # Ray Serve fallback/tamper integrity + GRPO/RLVR E2E tests
│   ├── test_eval_gate.py                   # Threshold & regression delta validation tests
│   ├── test_grpo_rlvr.py                   # RLVR verifiers, GRPO group advantages & VeRL spec tests
│   ├── test_training_math_and_dedup.py     # MinHash fuzzy dedup, decontamination & ZeRO-3 memory math
│   └── test_ingestion.py                   # SHA-256 deduplication, sharding, and vector normalization
├── justfile
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

## Core Engineering Highlights

1. **PyTorch FSDP2 (`fully_shard` / `DTensor`) + TorchTitan N-D Mesh + LoRA / GRPO**:
   - `pipeline/ddp_fsdp_trainer.py` plans composable FSDP2 (`fully_shard`, `MixedPrecisionPolicy`, `CPUOffloadPolicy`) across `DeviceMesh(dp_shard, cp, tp, ep, pp)` with FP8 / OCP MXFP8 (`E8M0` block-32 via TorchAO) and `FlexAttention` + Ring Context Parallelism.
   - `pipeline/grpo_rlvr.py` implements critic-free GRPO group-normalized advantage estimation, clipped surrogate + unbiased KL loss, and deterministic RLVR verifiers (numeric, JSON schema, assertion suites).
   - Includes a deterministic pure-Python low-rank adapter trainer (`W0 + (alpha/r) * B @ A`) that computes real gradient updates, decreasing eval loss across epochs, and serializes SHA-256 verified adapter weights for local CPU CI.

2. **High-Throughput Data & Vector Infrastructure**:
   - `ingestion/stream_ingest.py` & `ingestion/fuzzy_dedup.py` normalize Alpaca/ShareGPT/OpenAI formats with SHA-256 exact dedup, 64-perm MinHash-LSH fuzzy dedup, and n-gram eval decontamination; `ingestion/sequence_packer.py` emits `cu_seqlens`, `position_ids`, and `document_ids` for FlashAttention / FlexAttention.
   - `storage/minio-deployment.yaml` provisions S3-compatible buckets (`datasets`, `checkpoints`, `model-registry`) via an automated `mc` initialization Job, alongside Qdrant and pgvector HNSW deployments.

3. **Automated Evaluation Gate, Sigstore OMS Provenance & Atomic Rollback**:
   - `registry/model_eval_gate.py` enforces `eval_loss <= 1.60`, `perplexity <= 5.00`, `safety_pass_rate >= 0.95`, `p95_latency_ms <= 250`, optional `verifiable_reward_rate`, and blocks candidate regressions (`delta_loss > +0.05` vs active production).
   - `registry/model_signing.py` & `registry/storage_backend.py` generate detached OpenSSF Model Signing (OMS) / Sigstore v0.3 provenance bundles, reject unsafe pickle containers (`.pt`/`.pkl`/`.bin`), and perform fsync-backed atomic manifest swaps (`write .tmp -> fsync -> replace`) for O(1) rollbacks.

---

## Local-First Validation

```bash
# 1. Run end-to-end pipeline, evaluation gate, ingestion & rollback tests
uv run --with pydantic --with boto3 --with httpx --with pyyaml --with pytest pytest -v tests/

# 2. Execute full local pipeline orchestration run (SFT or GRPO+RLVR post-training)
uv run --with pydantic --with boto3 --with httpx --with pyyaml python3 pipeline/orchestrator.py --workdir /tmp/ft-run --version v1.1.0 --mode sft
uv run --with pydantic --with boto3 --with httpx --with pyyaml python3 pipeline/orchestrator.py --workdir /tmp/ft-run-grpo --version v1.2.0 --mode grpo

# 3. Inspect registry state & audit log
uv run --with pydantic python3 registry/promotion_rollback.py --manifest /tmp/ft-run/registry/active_model_manifest.json status
```

---

## Documentation Index

- [Pipeline Architecture & Component Contracts](docs/architecture.md)
- [PyTorch FSDP & LoRA / QLoRA Mechanics](docs/fsdp-and-lora-mechanics.md)
- [Model Registry State Machine & Rollback](docs/registry-and-rollback.md)
- [3D Parallelism, torch.compile & Post-Training (DPO/GRPO)](docs/post-training-and-3d-parallelism.md)
