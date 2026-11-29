#!/usr/bin/env python3
"""High-Throughput Streaming Data Ingestion & Deduplication Pipeline.

Reads JSONL instruction corpora, computes SHA-256 content hashes for exact
deduplication, formats instruction/response chat templates, shards into fixed-size
training batches, and optionally syncs shards to MinIO/S3. Uses Ray Data when
available and falls back to streaming Python generators for local CI runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ingestion.fuzzy_dedup import deduplicate_and_filter_contamination


def format_training_record(raw: dict[str, Any]) -> str:
    """Normalize Alpaca, ShareGPT, OpenAI messages, or plain text records."""
    if isinstance(raw.get("messages"), list):
        parts = [
            f"<|{m.get('role', 'user')}|>\n{str(m.get('content', '')).strip()}"
            for m in raw["messages"]
            if isinstance(m, dict)
        ]
        return "\n\n".join(parts)
    if isinstance(raw.get("conversations"), list):
        parts = [
            f"<|{c.get('from', 'human')}|>\n{str(c.get('value', '')).strip()}"
            for c in raw["conversations"]
            if isinstance(c, dict)
        ]
        return "\n\n".join(parts)
    if "instruction" in raw or "response" in raw:
        instruction = str(raw.get("instruction", "")).strip()
        response = str(raw.get("response", "")).strip()
        return f"### Instruction:\n{instruction}\n\n### Response:\n{response}"
    return str(raw.get("text", "")).strip()


def iter_deduplicated_records(
    input_path: Path, min_chars: int = 24
) -> Iterator[dict[str, str]]:
    seen_hashes: set[str] = set()
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            combined = format_training_record(raw)
            if len(combined) < min_chars:
                continue
            digest = hashlib.sha256(combined.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            yield {
                "id": str(raw.get("id", digest[:12])),
                "hash": digest,
                "text": combined,
                "char_len": str(len(combined)),
            }


def write_sharded_dataset(
    input_path: Path,
    output_dir: Path,
    shard_size: int = 64,
    fuzzy_dedup: bool = False,
    eval_prompts: list[str] | None = None,
    similarity_threshold: float = 0.80,
) -> dict[str, int | list[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: list[str] = []
    records = list(iter_deduplicated_records(input_path))
    dedup_stats: dict[str, int] = {}
    if fuzzy_dedup:
        records, dedup_stats = deduplicate_and_filter_contamination(
            records,
            eval_prompts=eval_prompts,
            similarity_threshold=similarity_threshold,
        )

    def flush(shard_idx: int, rows: list[dict[str, str]]) -> None:
        shard_file = output_dir / f"shard-{shard_idx:04d}.jsonl"
        with shard_file.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row) + "\n")
        shard_paths.append(str(shard_file))

    for shard_idx, start in enumerate(range(0, len(records), shard_size)):
        flush(shard_idx, records[start : start + shard_size])

    result: dict[str, Any] = {
        "total_kept": len(records),
        "num_shards": len(shard_paths),
        "shards": shard_paths,
    }
    if dedup_stats:
        result["fuzzy_dedup"] = dedup_stats
    return result


def upload_shards_to_s3(
    shard_paths: list[str], bucket: str, prefix: str, endpoint_url: str | None = None
) -> list[str]:
    import boto3

    s3 = boto3.client("s3", endpoint_url=endpoint_url)
    uris: list[str] = []
    for sp in shard_paths:
        p = Path(sp)
        key = f"{prefix.strip('/')}/{p.name}"
        s3.upload_file(str(p), bucket, key)
        uris.append(f"s3://{bucket}/{key}")
    return uris


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate and shard training corpus")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--shard-size", type=int, default=64)
    parser.add_argument("--fuzzy-dedup", action="store_true")
    parser.add_argument("--s3-bucket", default=None)
    parser.add_argument("--s3-endpoint", default=None)
    args = parser.parse_args()

    stats = write_sharded_dataset(
        args.input, args.out_dir, shard_size=args.shard_size, fuzzy_dedup=args.fuzzy_dedup
    )
    if args.s3_bucket:
        uris = upload_shards_to_s3(
            stats["shards"],  # type: ignore[arg-type]
            args.s3_bucket,
            "curated",
            endpoint_url=args.s3_endpoint,
        )
        stats["s3_uris"] = uris
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
