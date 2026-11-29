# 3D Parallelism, torch.compile & Post-Training (DPO / GRPO)

## 1. Combining 3D Parallelism + Context Parallelism

When scaling beyond single-node FSDP:
- **Tensor Parallelism ($TP \le 8$)**: Intra-node NVLink only; splits attention heads and MLP hidden dimensions.
- **Pipeline Parallelism ($PP$)**: Inter-node across transformer layer blocks; requires micro-batching (1F1B schedule) to bound pipeline bubble overhead $\frac{PP - 1}{M + PP - 1}$.
- **Data Parallelism ($DP$ / FSDP)**: Replicates/shards across identical pipeline replicas; overlaps `AllGather` and `ReduceScatter` with compute.
- **Context Parallelism ($CP$)**: Splits long sequences (64k–128k+ tokens) across GPUs using Ring Attention (`allgather` / `alltoall` KV rotation) or PyTorch `FlexAttention` block masks (`document_ids` from `ingestion/sequence_packer.py`) so activation memory scales as $S / CP$.
- **Expert Parallelism ($EP$)**: Shards MoE routed experts across ranks using DeepEP / TorchAO `moe_training.ep` grouped GEMMs (`MXFP8GroupedExpertsConverter`) so token dispatch/combine overlaps with MXFP8 compute.
- **TorchTitan Reference Stack**: PyTorch's native N-D pre-training/fine-tuning stack composing **FSDP2 (`fully_shard`)**, `TP`, `CP`, `EP`, and `PP` over `DeviceMesh` without external wrapper bloat.

## 2. Eliminating Python Overhead (`torch.compile` + CUDA Graphs)

- **`torch.compile(model, mode="reduce-overhead")`**: Uses TorchInductor to fuse elementwise ops (RoPE, RMSNorm, SiLU) and `FlexAttention` score mods into single Triton kernels, cutting HBM round-trips.
- **CUDA Graphs**: Captures a static sequence of GPU kernels into a single replayable DAG, dropping CPU kernel-launch overhead from ~10–20us/op to a single launch per decode or training step.

## 3. Post-Training Infrastructure (VeRL, GRPO & RLVR on Ray)

Modern reasoning post-training stacks (**VeRL** 3D-HybridEngine on **Ray**) pair critic-free **GRPO** (Group Relative Policy Optimization) with **RLVR** (Reinforcement Learning with Verifiable Rewards — unit tests, numeric/symbolic math checkers, JSON schema verifiers) rather than learned proxy reward models (implemented in `pipeline/grpo_rlvr.py`):
1. **Rollout Actors (vLLM V1 / SGLang)**: Generate $G$ candidate reasoning trajectories per prompt (`GRPO`) with high-throughput continuous batching.
2. **RLVR Verifier / Reward Actors**: Execute deterministic verifiers (`verify_numeric_answer`, `verify_json_schema`, `verify_test_assertions`) in parallel on CPU/sandbox workers.
3. **Policy Training Actors (PyTorch FSDP2 / TorchTitan)**: Compute group-normalized advantages $A_i = (r_i - \mu) / (\sigma + \epsilon)$ and clipped surrogate + unbiased Schulman KL loss over verified rollouts, resharding weights back to vLLM engines via NCCL (`3D-HybridEngine`) or Ray Train v2 async checkpoints (`CheckpointUploadMode.ASYNC`).
