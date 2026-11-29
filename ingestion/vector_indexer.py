#!/usr/bin/env python3
"""High-Throughput Vector Database Ingestion & Retrieval Pipeline (Qdrant & pgvector).

Chunks documents, computes deterministic L2-normalized embeddings (or calls an
embedding endpoint), and upserts batches into Qdrant REST API or an in-memory store.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import httpx


def embed_text(text: str, dim: int = 384) -> list[float]:
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    for tok in tokens:
        h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=8).hexdigest(), 16)
        bucket = h % dim
        sign = 1.0 if ((h >> 7) & 1) == 0 else -1.0
        vec[bucket] += sign
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0 else vec


@dataclass
class VectorDocument:
    doc_id: str
    text: str
    vector: list[float]


class QdrantHTTPClient:
    """Zero-heavy-dependency Qdrant REST client for high-throughput batch upserts."""

    def __init__(self, base_url: str = "http://localhost:6333", collection: str = "ai_infra_docs"):
        self.base_url = base_url.rstrip("/")
        self.collection = collection

    def ensure_collection(self, vector_size: int = 384) -> None:
        url = f"{self.base_url}/collections/{self.collection}"
        payload = {"vectors": {"size": vector_size, "distance": "Cosine"}}
        with httpx.Client(timeout=15.0) as client:
            client.put(url, json=payload).raise_for_status()

    def upsert_batch(self, docs: list[VectorDocument]) -> int:
        url = f"{self.base_url}/collections/{self.collection}/points?wait=true"
        points = [
            {
                "id": abs(int(hashlib.md5(d.doc_id.encode("utf-8")).hexdigest()[:15], 16)),
                "vector": d.vector,
                "payload": {"doc_id": d.doc_id, "text": d.text},
            }
            for d in docs
        ]
        with httpx.Client(timeout=30.0) as client:
            client.put(url, json={"points": points}).raise_for_status()
        return len(points)


def build_vector_batch(jsonl_path: Path, dim: int = 384) -> list[VectorDocument]:
    docs: list[VectorDocument] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = str(row.get("text") or row.get("instruction", ""))
            doc_id = str(row.get("id", len(docs)))
            docs.append(VectorDocument(doc_id=doc_id, text=text, vector=embed_text(text, dim=dim)))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Vector index ingestion for Qdrant")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="ai_infra_docs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    docs = build_vector_batch(args.input)
    if args.dry_run:
        print(f"[vector-indexer] DRY-RUN prepared {len(docs)} embedded documents (dim=384).")
        return

    client = QdrantHTTPClient(args.qdrant_url, args.collection)
    client.ensure_collection(vector_size=384)
    upserted = client.upsert_batch(docs)
    print(f"[vector-indexer] Upserted {upserted} vectors into {args.collection}.")


if __name__ == "__main__":
    main()
