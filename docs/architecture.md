# Distributed Training Pipeline Architecture

`distributed-finetuning-pipeline` orchestrates data ingestion, distributed training, quality evaluation, and registry promotion/rollback on Kubernetes using KubeRay, MinIO, and Qdrant/pgvector.

## Pipeline Lifecycle

```mermaid
flowchart TB
    RAW["Raw JSONL / Parquet"] --> ING["stream_ingest.py\nSHA-256 Dedup & Sharding"]
    ING --> MINIO["MinIO S3 (:9000)\ndatasets / checkpoints / registry"]
    ING --> VEC["vector_indexer.py\nQdrant (:6333) & pgvector (:5432)"]
    MINIO --> RAY["KubeRay RayCluster / RayJob"]
    RAY --> FSDP["ddp_fsdp_trainer.py\nPyTorch FSDP (ZeRO-3) + LoRA"]
    FSDP --> GATE["model_eval_gate.py\nLoss, Perplexity, Safety, Regression"]
    GATE -->|"Pass"| PROM["Promote to PRODUCTION"]
    GATE -->|"Fail"| ROLL["Reject / Instant Rollback"]
    PROM --> SERVE["Ray Serve LoRA Multiplexer"]
```

## Component Boundaries

1. **Data Layer (`storage/`, `ingestion/`)**:
   - `stream_ingest.py` normalizes Alpaca, ShareGPT (`conversations`), and OpenAI (`messages`) corpora, computes SHA-256 hashes for exact dedup, optionally applies MinHash-LSH fuzzy dedup & n-gram benchmark decontamination (`fuzzy_dedup.py`), and partitions output into fixed-size JSONL shards.
   - `sequence_packer.py` packs variable-length token sequences via First-Fit Decreasing, emitting `cu_seqlens`, `max_seqlen`, `position_ids`, and `document_ids` for FlashAttention varlen kernels and PyTorch `FlexAttention` block masks.
   - `vector_indexer.py` builds 384-dimensional normalized embeddings and upserts batches into Qdrant (`HNSW m=16, ef_construct=128`) or PostgreSQL `pgvector` (`HNSW vector_cosine_ops`).
2. **Compute Layer (`ray/`, `pipeline/`)**:
   - `ray-cluster-gpu.yaml` runs KubeRay v1.2+ with Ray 2.43+ (`RAY_TRAIN_V2_ENABLED=1`), pins the Ray head (`num-cpus=0`) to the CPU system pool with `/dev/shm` (`4Gi`) for Plasma, and autoscales 1 to 8 GPU workers with `/dev/shm` (`16Gi`) for NCCL/Plasma shared-memory transport.
   - `ray_train_job.py` launches distributed training via Ray Train v2 `TorchTrainer` (`RunConfig` + `ScalingConfig`); `ddp_fsdp_trainer.py` plans FSDP2 (`fully_shard` + `DTensor` + `DeviceMesh`), and `grpo_rlvr.py` implements GRPO + verifiable rewards.
3. **MLOps Governance (`registry/`)**:
   - `storage_backend.py` & `model_signing.py` perform fsync-backed atomic temporary-file writes (`write -> fsync -> os.replace`) for registry manifests with SHA-256 artifact checksums, detached OpenSSF Model Signing (OMS / Sigstore v0.3) provenance bundles, SafeTensors format enforcement, and append-only audit logs.
   - `model_eval_gate.py` enforces absolute ceilings (including optional `verifiable_reward_rate`) and relative regression deltas against the currently active production model.
