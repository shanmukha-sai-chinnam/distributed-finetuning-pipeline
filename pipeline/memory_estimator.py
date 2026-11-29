#!/usr/bin/env python3
"""Distributed Training Per-GPU VRAM Estimator (DDP vs FSDP2/ZeRO-1/2/3, CP, FP8/MXFP8 & LoRA/QLoRA).

Uses declarative `ZERO_STAGE_SPECS` and `PRECISION_SPECS` tables rather than branching per stage.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ZeROShardSpec:
    stage: int
    label: str
    shard_weights: bool
    shard_grads: bool
    shard_optimizer: bool


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    weight_bytes: float
    grad_bytes: float
    act_scale: float


ZERO_STAGE_SPECS: dict[int, ZeROShardSpec] = {
    0: ZeROShardSpec(0, "DDP", shard_weights=False, shard_grads=False, shard_optimizer=False),
    1: ZeROShardSpec(1, "ZeRO-1", shard_weights=False, shard_grads=False, shard_optimizer=True),
    2: ZeROShardSpec(2, "ZeRO-2", shard_weights=False, shard_grads=True, shard_optimizer=True),
    3: ZeROShardSpec(3, "FSDP/ZeRO-3", shard_weights=True, shard_grads=True, shard_optimizer=True),
}

PRECISION_SPECS: dict[str, PrecisionSpec] = {
    "bf16": PrecisionSpec("bf16", weight_bytes=2.0, grad_bytes=2.0, act_scale=1.0),
    "fp8": PrecisionSpec("fp8", weight_bytes=1.0, grad_bytes=2.0, act_scale=0.5),
    # OCP MXFP8: 1 byte FP8 payload + 1 byte E8M0 scale per 32 elements = 1.03125 B/param
    "mxfp8": PrecisionSpec("mxfp8", weight_bytes=1.03125, grad_bytes=2.0, act_scale=0.52),
}


@dataclass(frozen=True)
class TrainingMemoryEstimate:
    params_b: float
    dp_size: int
    tp_size: int
    pp_size: int
    zero_stage: int
    lora_trainable_frac: float
    qlora_nf4: bool
    weights_gib: float
    gradients_gib: float
    optimizer_gib: float
    activations_gib: float
    total_per_gpu_gib: float
    cp_size: int = 1
    precision: str = "bf16"


def estimate_training_memory_gib(
    params_b: float = 8.03,
    dp_size: int = 8,
    tp_size: int = 1,
    pp_size: int = 1,
    zero_stage: int = 3,
    lora_trainable_frac: float = 1.0,
    qlora_nf4: bool = False,
    micro_batch_size: int = 2,
    seq_len: int = 4096,
    hidden_dim: int = 4096,
    num_layers: int = 32,
    activation_checkpointing: bool = True,
    cp_size: int = 1,
    precision: str = "bf16",
) -> TrainingMemoryEstimate:
    """Compute per-GPU static + activation VRAM for mixed-precision AdamW with N-D parallelism."""
    if params_b <= 0:
        raise ValueError("params_b must be > 0")
    if dp_size < 1 or tp_size < 1 or pp_size < 1 or cp_size < 1:
        raise ValueError("dp_size, tp_size, pp_size, and cp_size must be >= 1")
    if not (0.0 < lora_trainable_frac <= 1.0):
        raise ValueError("lora_trainable_frac must be in (0.0, 1.0]")
    if zero_stage not in ZERO_STAGE_SPECS:
        raise ValueError("zero_stage must be 0, 1, 2, or 3")
    if precision not in PRECISION_SPECS:
        raise ValueError(f"precision must be one of {sorted(PRECISION_SPECS)}")

    shard_spec = ZERO_STAGE_SPECS[zero_stage]
    prec_spec = PRECISION_SPECS[precision]
    base_params_per_model_shard = (params_b * 1e9) / (tp_size * pp_size)
    trainable_params = base_params_per_model_shard * lora_trainable_frac

    weight_bytes = 0.56 if qlora_nf4 else prec_spec.weight_bytes
    grad_bytes = prec_spec.grad_bytes
    opt_bytes = 12.0  # FP32 master copy (4B) + m (4B) + v (4B)

    w_mem = (base_params_per_model_shard * weight_bytes) / (dp_size if shard_spec.shard_weights else 1)
    g_mem = (trainable_params * grad_bytes) / (dp_size if shard_spec.shard_grads else 1)
    o_mem = (trainable_params * opt_bytes) / (dp_size if shard_spec.shard_optimizer else 1)

    bytes_per_layer_act = (
        micro_batch_size
        * seq_len
        * hidden_dim
        * (2.0 if activation_checkpointing else 24.0)
        * prec_spec.act_scale
    ) / (tp_size * cp_size)
    act_mem = bytes_per_layer_act * (num_layers / pp_size)

    gib = 1024**3
    w_gib = round(w_mem / gib, 2)
    g_gib = round(g_mem / gib, 2)
    o_gib = round(o_mem / gib, 2)
    a_gib = round(act_mem / gib, 2)

    return TrainingMemoryEstimate(
        params_b=params_b,
        dp_size=dp_size,
        tp_size=tp_size,
        pp_size=pp_size,
        zero_stage=zero_stage,
        lora_trainable_frac=lora_trainable_frac,
        qlora_nf4=qlora_nf4,
        weights_gib=w_gib,
        gradients_gib=g_gib,
        optimizer_gib=o_gib,
        activations_gib=a_gib,
        total_per_gpu_gib=round(w_gib + g_gib + o_gib + a_gib, 2),
        cp_size=cp_size,
        precision=precision,
    )


def compare_strategies(
    params_b: float = 8.03,
    dp_size: int = 8,
    include_mxfp8: bool = False,
) -> list[dict[str, object]]:
    configs: list[tuple[str, int, float, bool, str]] = [
        ("ddp-bf16-full", 0, 1.0, False, "bf16"),
        ("zero1-bf16-full", 1, 1.0, False, "bf16"),
        ("zero2-bf16-full", 2, 1.0, False, "bf16"),
        ("fsdp-zero3-bf16-full", 3, 1.0, False, "bf16"),
        ("fsdp-zero3-lora", 3, 0.005, False, "bf16"),
        ("qlora-nf4-single-gpu", 0, 0.005, True, "bf16"),
    ]
    if include_mxfp8:
        configs.append(("fsdp2-mxfp8-full", 3, 1.0, False, "mxfp8"))
    rows: list[dict[str, object]] = []
    for label, stage, lora_frac, nf4, prec in configs:
        eff_dp = 1 if label == "qlora-nf4-single-gpu" else dp_size
        est = estimate_training_memory_gib(
            params_b=params_b,
            dp_size=eff_dp,
            zero_stage=stage,
            lora_trainable_frac=lora_frac,
            qlora_nf4=nf4,
            precision=prec,
        )
        rows.append({"strategy": label, "fits_80gb_h100": est.total_per_gpu_gib <= 72.0, **asdict(est)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed Training VRAM Estimator")
    parser.add_argument("--params-b", type=float, default=8.03)
    parser.add_argument("--dp", type=int, default=4)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    parser.add_argument("--zero-stage", type=int, choices=[0, 1, 2, 3], default=3)
    parser.add_argument("--precision", choices=sorted(PRECISION_SPECS), default="bf16")
    parser.add_argument("--lora-frac", type=float, default=0.005)
    parser.add_argument("--qlora", action="store_true")
    parser.add_argument("--compare-all", action="store_true")
    args = parser.parse_args()

    if args.compare_all:
        print(
            json.dumps(
                compare_strategies(params_b=args.params_b, dp_size=args.dp, include_mxfp8=True),
                indent=2,
            )
        )
        return

    est = estimate_training_memory_gib(
        params_b=args.params_b,
        dp_size=args.dp,
        tp_size=args.tp,
        pp_size=args.pp,
        cp_size=args.cp,
        zero_stage=args.zero_stage,
        precision=args.precision,
        lora_trainable_frac=args.lora_frac,
        qlora_nf4=args.qlora,
    )
    print(json.dumps(asdict(est), indent=2))


if __name__ == "__main__":
    main()
