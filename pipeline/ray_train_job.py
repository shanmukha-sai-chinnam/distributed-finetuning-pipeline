#!/usr/bin/env python3
"""Ray Train v2 Distributed Fine-Tuning Job Orchestrator."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Enable Ray Train v2 decoupled architecture (standard in Ray 2.51+, opt-in in 2.43-2.50)
os.environ.setdefault("RAY_TRAIN_V2_ENABLED", "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pipeline.config import PipelineConfig
from pipeline.ddp_fsdp_trainer import run_torch_fsdp_if_available


def execute_training_job(
    shards: list[Path],
    output_dir: Path,
    cfg: PipelineConfig,
    storage_path: str | None = None,
) -> dict[str, Any]:
    """Run training on Ray Train v2 TorchTrainer when Ray is installed, or locally in-process."""
    try:
        from ray.train import RunConfig, ScalingConfig
        from ray.train.torch import TorchTrainer

        from ray import train

        def worker_fn(loop_cfg: dict[str, Any]) -> None:
            rank = train.get_context().get_world_rank()
            worker_out = Path(loop_cfg["output_dir"]) / f"rank-{rank}"
            metrics = run_torch_fsdp_if_available(
                [Path(p) for p in loop_cfg["shards"]],
                worker_out,
                PipelineConfig(**loop_cfg["config"]),
            )
            train.report(metrics)

        run_cfg = RunConfig(
            name=f"{cfg.model_id.replace('/', '_')}-{cfg.version}",
            storage_path=storage_path,
        )
        trainer = TorchTrainer(
            train_loop_per_worker=worker_fn,
            train_loop_config={
                "shards": [str(s) for s in shards],
                "output_dir": str(output_dir),
                "config": cfg.model_dump(),
            },
            scaling_config=ScalingConfig(
                num_workers=cfg.num_workers,
                use_gpu=cfg.use_gpu,
                resources_per_worker={"CPU": 1, "GPU": 1 if cfg.use_gpu else 0},
            ),
            run_config=run_cfg,
        )
        result = trainer.fit()
        return dict(result.metrics)
    except ImportError:
        return run_torch_fsdp_if_available(shards, output_dir, cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed Fine-Tuning on Ray")
    parser.add_argument("--shards-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/run-001"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--version", default="v1.1.0")
    args = parser.parse_args()

    shards = sorted(args.shards_dir.glob("*.jsonl"))
    cfg = PipelineConfig(num_workers=args.workers, use_gpu=args.gpu, version=args.version)
    metrics = execute_training_job(shards, args.out_dir, cfg)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
