from pathlib import Path

from ingestion.sample_dataset import generate_dataset
from ingestion.stream_ingest import write_sharded_dataset
from ingestion.vector_indexer import build_vector_batch


def test_ingestion_dedup_and_vector_batch(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    generate_dataset(raw, num_records=20)

    # Append a duplicate line to verify SHA-256 deduplication
    first_line = raw.read_text(encoding="utf-8").splitlines()[0]
    with raw.open("a", encoding="utf-8") as f:
        f.write(first_line + "\n")

    stats = write_sharded_dataset(raw, tmp_path / "shards", shard_size=10)
    assert stats["total_kept"] == 20
    assert stats["num_shards"] == 2

    docs = build_vector_batch(Path(stats["shards"][0]))  # type: ignore[index]
    assert len(docs) == 10
    assert len(docs[0].vector) == 384
    norm_sq = sum(v * v for v in docs[0].vector)
    assert abs(norm_sq - 1.0) < 1e-6


def test_chat_record_normalization_and_fuzzy_ingest(tmp_path: Path):
    import json

    raw = tmp_path / "chat.jsonl"
    rows = [
        {
            "id": "openai-1",
            "messages": [
                {"role": "user", "content": "Explain PyTorch FSDP2 fully_shard DTensor placement."},
                {"role": "assistant", "content": "fully_shard converts parameters in-place to DTensor."},
            ],
        },
        {
            "id": "sharegpt-1",
            "conversations": [
                {"from": "human", "value": "How does GRPO differ from PPO in VeRL?"},
                {"from": "gpt", "value": "GRPO removes the critic and normalizes rewards per group."},
            ],
        },
    ]
    raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    stats = write_sharded_dataset(raw, tmp_path / "shards", shard_size=10, fuzzy_dedup=True)
    assert stats["total_kept"] == 2
    assert "fuzzy_dedup" in stats
