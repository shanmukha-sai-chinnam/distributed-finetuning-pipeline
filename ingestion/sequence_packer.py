"""Variable-length sequence bin-packer emitting FlashAttention cu_seqlens and FlexAttention masks."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PackedChunk:
    token_ids: list[int]
    cu_seqlens: list[int]
    padding_tokens: int
    position_ids: list[int] = field(default_factory=list)
    document_ids: list[int] = field(default_factory=list)
    max_seqlen: int = 0


@dataclass(frozen=True)
class PackingStats:
    input_sequences: int
    packed_chunks: int
    total_tokens: int
    packing_efficiency: float
    naive_padded_tokens: int


def pack_sequences(
    sequences: list[list[int]],
    max_seq_len: int = 4096,
    pad_token_id: int = 0,
    pad_to_max: bool = True,
) -> tuple[list[PackedChunk], PackingStats]:
    """Pack variable-length sequences via First-Fit Decreasing with cu_seqlens & FlexAttention doc IDs."""
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")

    cleaned = [seq[:max_seq_len] for seq in sequences if seq]
    ordered = sorted(cleaned, key=len, reverse=True)

    bins: list[list[list[int]]] = []
    bin_lengths: list[int] = []

    for seq in ordered:
        placed = False
        for idx, cur_len in enumerate(bin_lengths):
            if cur_len + len(seq) <= max_seq_len:
                bins[idx].append(seq)
                bin_lengths[idx] += len(seq)
                placed = True
                break
        if not placed:
            bins.append([seq])
            bin_lengths.append(len(seq))

    chunks: list[PackedChunk] = []
    for bucket in bins:
        tokens: list[int] = []
        position_ids: list[int] = []
        document_ids: list[int] = []
        cu_seqlens = [0]
        max_seqlen = 0
        for doc_idx, seq in enumerate(bucket):
            tokens.extend(seq)
            position_ids.extend(range(len(seq)))
            document_ids.extend([doc_idx] * len(seq))
            cu_seqlens.append(len(tokens))
            max_seqlen = max(max_seqlen, len(seq))
        pad_len = (max_seq_len - len(tokens)) if pad_to_max else 0
        if pad_len > 0:
            tokens.extend([pad_token_id] * pad_len)
            position_ids.extend([0] * pad_len)
            document_ids.extend([-1] * pad_len)
        chunks.append(
            PackedChunk(
                token_ids=tokens,
                cu_seqlens=cu_seqlens,
                padding_tokens=pad_len,
                position_ids=position_ids,
                document_ids=document_ids,
                max_seqlen=max_seqlen,
            )
        )

    real_tokens = sum(len(s) for s in cleaned)
    total_capacity = len(chunks) * max_seq_len if chunks else 1
    stats = PackingStats(
        input_sequences=len(cleaned),
        packed_chunks=len(chunks),
        total_tokens=real_tokens,
        packing_efficiency=round(real_tokens / total_capacity, 4),
        naive_padded_tokens=len(cleaned) * max_seq_len,
    )
    return chunks, stats
