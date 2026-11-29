"""Typed configuration models for distributed fine-tuning, N-D parallelism, and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class LoRAConfig(BaseModel):
    rank: int = Field(default=16, ge=1, le=256)
    alpha: int = Field(default=32, ge=1)
    dropout: float = Field(default=0.05, ge=0.0, le=0.5)
    target_modules: list[str] = Field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj"]
    )
    use_qlora_nf4: bool = False


class FSDPConfig(BaseModel):
    use_fsdp2: bool = True  # Composable torch.distributed.fsdp.fully_shard + DTensor
    sharding_strategy: str = "FULL_SHARD"  # FULL_SHARD (ZeRO-3) | SHARD_GRAD_OP (ZeRO-2)
    mixed_precision: Literal["bf16", "fp16", "fp8", "mxfp8"] = "bf16"
    reduce_dtype: Literal["float32", "bf16"] = "float32"
    activation_checkpointing: bool = True
    cpu_offload: bool = False
    reshard_after_forward: bool = True
    torch_compile: bool = True


class ParallelismConfig(BaseModel):
    """TorchTitan N-D DeviceMesh dimensions and long-context attention settings."""

    tp_size: int = Field(default=1, ge=1)
    cp_size: int = Field(default=1, ge=1)
    ep_size: int = Field(default=1, ge=1)
    pp_size: int = Field(default=1, ge=1)
    cp_comm_mode: Literal["allgather", "alltoall"] = "allgather"
    attention_backend: Literal["flex_attention", "flash_attention_3", "sdpa"] = "flex_attention"


class PostTrainingConfig(BaseModel):
    """Configuration for SFT, DPO, or VeRL-style GRPO + RLVR post-training."""

    method: Literal["sft", "dpo", "grpo"] = "sft"
    group_size: int = Field(default=8, ge=2)
    kl_coef: float = Field(default=0.04, ge=0.0)
    clip_eps: float = Field(default=0.2, gt=0.0, le=1.0)
    use_verifiable_rewards: bool = True


class EvalThresholds(BaseModel):
    max_eval_loss: float = 1.60
    max_perplexity: float = 5.00
    max_regression_loss_delta: float = 0.05
    min_safety_pass_rate: float = 0.95
    min_verifiable_reward_rate: float | None = None


class PipelineConfig(BaseModel):
    model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    version: str = "v1.1.0"
    num_workers: int = 2
    use_gpu: bool = False
    epochs: int = 4
    batch_size: int = 8
    learning_rate: float = 2e-4
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    fsdp: FSDPConfig = Field(default_factory=FSDPConfig)
    parallelism: ParallelismConfig = Field(default_factory=ParallelismConfig)
    post_training: PostTrainingConfig = Field(default_factory=PostTrainingConfig)
    thresholds: EvalThresholds = Field(default_factory=EvalThresholds)
