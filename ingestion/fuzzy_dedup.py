#!/usr/bin/env python3
"""MinHash-LSH Fuzzy Deduplication & Evaluation Contamination Filter.

Detects near-duplicate training records (paraphrases, minor formatting edits)
and filters training samples that overlap with held-out benchmark prompts.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict


def _shingles(text: str, k: int = 3) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def compute_minhash_signature(text: str, num_perm: int = 64, k: int = 3) -> list[int]:
    shingle_set = _shingles(text, k=k)
    if not shingle_set:
        return [0] * num_perm

    sig = [(1 << 64) - 1] * num_perm
    for sh in shingle_set:
        base = hashlib.blake2b(sh.encode("utf-8"), digest_size=16).digest()
        h1 = int.from_bytes(base[:8], "big")
        h2 = int.from_bytes(base[8:], "big") | 1
        for i in range(num_perm):
            val = (h1 + i * h2) & ((1 << 64) - 1)
            sig[i] = min(sig[i], val)
    return sig


def jaccard_from_minhash(sig_a: list[int], sig_b: list[int]) -> float:
    matches = sum(1 for a, b in zip(sig_a, sig_b) if a == b)
    return matches / float(len(sig_a))


def _token_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if len(tokens) < n:
        return set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def deduplicate_and_filter_contamination(
    records: list[dict[str, str]],
    eval_prompts: list[str] | None = None,
    similarity_threshold: float = 0.80,
    bands: int = 16,
    rows: int = 4,
    ngram_decontam_n: int | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
    num_perm = bands * rows
    eval_list = eval_prompts or []
    eval_sigs = [compute_minhash_signature(p, num_perm=num_perm) for p in eval_list]
    eval_ngrams: set[tuple[str, ...]] = set()
    if ngram_decontam_n is not None and ngram_decontam_n > 0:
        for p in eval_list:
            eval_ngrams.update(_token_ngrams(p, ngram_decontam_n))

    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = defaultdict(list)
    kept_sigs: list[list[int]] = []
    kept: list[dict[str, str]] = []
    contaminated = 0
    fuzzy_dupes = 0

    for rec in records:
        text = str(rec.get("text") or rec.get("instruction", ""))
        sig = compute_minhash_signature(text, num_perm=num_perm)

        # 1. Benchmark contamination check (MinHash similarity + optional exact n-gram overlap)
        is_contaminated = any(
            jaccard_from_minhash(sig, es) >= similarity_threshold for es in eval_sigs
        )
        if not is_contaminated and eval_ngrams and ngram_decontam_n is not None:
            is_contaminated = bool(_token_ngrams(text, ngram_decontam_n) & eval_ngrams)
        if is_contaminated:
            contaminated += 1
            continue

        # 2. LSH band lookup against already accepted records
        candidate_indices: set[int] = set()
        for b in range(bands):
            band_key = (b, tuple(sig[b * rows : (b + 1) * rows]))
            candidate_indices.update(buckets[band_key])

        is_dup = any(
            jaccard_from_minhash(sig, kept_sigs[idx]) >= similarity_threshold
            for idx in candidate_indices
        )
        if is_dup:
            fuzzy_dupes += 1
            continue

        new_idx = len(kept)
        for b in range(bands):
            band_key = (b, tuple(sig[b * rows : (b + 1) * rows]))
            buckets[band_key].append(new_idx)
        kept_sigs.append(sig)
        kept.append(rec)

    return kept, {
        "input_count": len(records),
        "kept_count": len(kept),
        "fuzzy_duplicates_removed": fuzzy_dupes,
        "contaminated_removed": contaminated,
    }
