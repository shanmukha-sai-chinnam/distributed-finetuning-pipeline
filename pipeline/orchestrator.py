#!/usr/bin/env python3
"""End-to-End Fine-Tuning Pipeline Orchestrator.

Executes: Dataset Generation/Ingestion -> Deduplication & Sharding ->
Distributed Training -> Evaluation Gate -> Registry Registration & Promotion
(or automatic Rollback on gate failure).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Literal

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingestion.sample_dataset import generate_dataset
from ingestion.stream_ingest import write_sharded_dataset
from pipeline.config import FSDPConfig, PipelineConfig, PostTrainingConfig
from pipeline.grpo_rlvr import run_grpo_rlvr_post_training
from pipeline.ray_train_job import execute_training_job
from registry.model_eval_gate import evaluate_metrics
from registry.model_signing import sign_model_artifact
from registry.storage_backend import ModelRegistryStore


def _prepare_raw_dataset(raw_path: Path, dataset: str | None) -> Path:
    if dataset is None:
        return generate_dataset(raw_path, num_records=96)
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset.startswith("s3://"):
        import boto3

        bucket, _, key = dataset[5:].partition("/")
        s3 = boto3.client("s3", endpoint_url=os.getenv("AWS_ENDPOINT_URL"))
        s3.download_file(bucket, key, str(raw_path))
        return raw_path
    src = Path(dataset)
    if not src.exists():
        raise FileNotFoundError(f"Dataset path not found: {src}")
    if src.resolve() != raw_path.resolve():
        shutil.copyfile(src, raw_path)
    return raw_path


def _apply_grpo_post_training(
    cfg: PipelineConfig,
    shard_paths: list[Path],
    artifact_dir: Path,
    metrics: dict[str, Any],
) -> dict[str, Any]:
    """Run GRPO + RLVR post-training, attach metrics, and update adapter artifact digest."""
    grpo_summary = run_grpo_rlvr_post_training(cfg, shard_paths=shard_paths)
    adapter_path = Path(metrics["adapter_artifact"])
    adapter_payload = json.loads(adapter_path.read_text(encoding="utf-8"))
    adapter_payload["post_training"] = {
        "mode": "grpo",
        "verifiable_reward_rate": grpo_summary["verifiable_reward_rate"],
        "initial_verifiable_reward_rate": grpo_summary["initial_verifiable_reward_rate"],
        "grpo_total_loss": grpo_summary["grpo_total_loss"],
        "grpo_kl_divergence": grpo_summary["grpo_kl_divergence"],
        "verl_hybrid_engine": grpo_summary["verl_hybrid_engine"],
    }
    updated_bytes = (json.dumps(adapter_payload, indent=2) + "\n").encode("utf-8")
    adapter_path.write_bytes(updated_bytes)

    metrics["verifiable_reward_rate"] = grpo_summary["verifiable_reward_rate"]
    metrics["grpo_rlvr"] = grpo_summary
    metrics["artifact_sha256"] = hashlib.sha256(updated_bytes).hexdigest()
    eval_metrics_path = artifact_dir / "eval_metrics.json"
    if eval_metrics_path.exists():
        eval_metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def run_end_to_end(
    workdir: Path,
    model_id: str,
    version: str,
    workers: int = 2,
    use_gpu: bool = False,
    max_eval_loss: float = 1.60,
    dataset: str | None = None,
    fuzzy_dedup: bool = False,
    mixed_precision: str = "bf16",
    mode: Literal["sft", "grpo"] = "sft",
    min_verifiable_reward_rate: float | None = None,
) -> dict[str, Any]:
    if mode not in ("sft", "grpo"):
        raise ValueError(f"Unsupported training mode: {mode}")

    raw_path = workdir / "data" / "raw.jsonl"
    shards_dir = workdir / "data" / "shards"
    artifact_dir = workdir / "artifacts" / version
    manifest_path = workdir / "registry" / "active_model_manifest.json"

    _prepare_raw_dataset(raw_path, dataset)
    shard_stats = write_sharded_dataset(
        raw_path, shards_dir, shard_size=48, fuzzy_dedup=fuzzy_dedup
    )
    shard_paths = [Path(p) for p in shard_stats["shards"]]  # type: ignore[index]

    cfg = PipelineConfig(
        model_id=model_id,
        version=version,
        num_workers=workers,
        use_gpu=use_gpu,
        fsdp=FSDPConfig(mixed_precision=mixed_precision),  # type: ignore[arg-type]
        post_training=PostTrainingConfig(method=mode),
    )
    metrics = execute_training_job(shard_paths, artifact_dir, cfg)
    metrics["mode"] = mode
    if mode == "grpo":
        metrics = _apply_grpo_post_training(cfg, shard_paths, artifact_dir, metrics)

    artifact_path = Path(metrics["adapter_artifact"])
    store = ModelRegistryStore(manifest_path)
    state = store.register_candidate(
        model_id=model_id,
        version=version,
        artifact_path=artifact_path,
        metrics=metrics,
        sign_provenance=False,
    )

    active_ver = state.get("active_version")
    baseline = (
        state["versions"][active_ver]["metrics"]
        if active_ver and active_ver in state.get("versions", {})
        else None
    )

    effective_min_rlvr = (
        min_verifiable_reward_rate
        if min_verifiable_reward_rate is not None
        else (0.75 if mode == "grpo" else None)
    )
    gate = evaluate_metrics(
        metrics,
        baseline=baseline,
        max_eval_loss=max_eval_loss,
        min_verifiable_reward_rate=effective_min_rlvr,
    )
    oms_bundle_path: str | None = None
    if gate.passed:
        final_state = store.promote(model_id, version)
        sig = sign_model_artifact(
            artifact_path=artifact_path,
            model_id=model_id,
            version=version,
            metrics=metrics,
        )
        oms_bundle_path = sig["bundle_path"]
        final_state["versions"][version]["sigstore_bundle"] = oms_bundle_path
        final_state["versions"][version]["provenance_sha256"] = sig["payload_sha256"]
        final_state["sigstore_bundle"] = oms_bundle_path
        final_state["oms_bundle_path"] = oms_bundle_path
        store._record_audit(
            final_state,
            "SIGN_OMS",
            version=version,
            bundle_path=oms_bundle_path,
            payload_sha256=sig["payload_sha256"],
        )
        store.save(final_state)
        outcome = "PROMOTED"
    else:
        versions = state.get("versions", {})
        if version in versions:
            versions[version]["stage"] = "REJECTED"
            store.save(state)
        final_state = state
        outcome = "REJECTED"

    return {
        "mode": mode,
        "outcome": outcome,
        "gate_passed": gate.passed,
        "gate_reasons": gate.reasons,
        "metrics": metrics,
        "registry_status": final_state["status"],
        "active_version": final_state["active_version"],
        "manifest_path": str(manifest_path),
        "sigstore_bundle": oms_bundle_path,
        "oms_bundle_path": oms_bundle_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end fine-tuning pipeline")
    parser.add_argument("--workdir", type=Path, default=Path(".pipeline_run"))
    parser.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--dataset", default=None, help="Optional local path or s3://bucket/key JSONL")
    parser.add_argument("--version", default="v1.1.0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--fuzzy-dedup", action="store_true")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp8", "mxfp8"], default="bf16")
    parser.add_argument("--mode", choices=["sft", "grpo"], default="sft")
    parser.add_argument("--max-loss", type=float, default=1.60)
    parser.add_argument("--min-rlvr", type=float, default=None)
    args = parser.parse_args()

    result = run_end_to_end(
        args.workdir,
        args.model,
        args.version,
        workers=args.workers,
        use_gpu=args.gpu,
        max_eval_loss=args.max_loss,
        dataset=args.dataset,
        fuzzy_dedup=args.fuzzy_dedup,
        mixed_precision=args.precision,
        mode=args.mode,
        min_verifiable_reward_rate=args.min_rlvr,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
