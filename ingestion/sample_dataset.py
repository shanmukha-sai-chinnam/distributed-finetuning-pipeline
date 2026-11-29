#!/usr/bin/env python3
"""Synthetic Instruction-Tuning Dataset Generator (ShareGPT/Alpaca JSONL)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DOMAIN_EXAMPLES = [
    (
        "Explain how PyTorch FSDP reduces per-GPU memory compared to standard DDP.",
        ("FSDP (ZeRO-3) shards model parameters, gradients, and optimizer states across all "
        "data-parallel ranks, reconstructing weights per layer via AllGather only during forward "
        "and backward execution."),
    ),
    (
        "Why does PagedAttention cut KV-cache memory waste in vLLM?",
        ("PagedAttention partitions each sequence KV-cache into fixed 16-token blocks mapped via "
        "non-contiguous block tables, eliminating pre-allocated contiguous buffer fragmentation."),
    ),
    (
        "How does LoRA reduce trainable parameter counts during fine-tuning?",
        ("LoRA freezes pretrained weights W0 and injects trainable low-rank matrices A and B "
        "such that deltaW = B @ A with rank r << d, reducing optimizer state memory by over 90%."),
    ),
    (
        "What Prometheus signals trigger KEDA autoscaling for LLM inference pods?",
        ("vllm:num_requests_waiting captures iteration queue saturation and "
        "vllm:gpu_cache_usage_perc captures KV-cache exhaustion before preemption."),
    ),
]


def generate_dataset(output_path: Path, num_records: int = 128) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for idx in range(num_records):
            prompt, response = DOMAIN_EXAMPLES[idx % len(DOMAIN_EXAMPLES)]
            record = {
                "id": f"sample-{idx:05d}",
                "instruction": f"[Variant {idx}] {prompt}",
                "response": response,
                "source": "synthetic-ai-infra-corpus",
            }
            f.write(json.dumps(record) + "\n")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic instruction JSONL dataset")
    parser.add_argument("--out", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument("--count", type=int, default=128)
    args = parser.parse_args()
    out = generate_dataset(args.out, args.count)
    print(f"[dataset] Generated {args.count} records at {out}")


if __name__ == "__main__":
    main()
