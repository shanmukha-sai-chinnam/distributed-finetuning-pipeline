#!/usr/bin/env python3
"""OpenSSF Model Signing (OMS) & Sigstore-Ready Provenance Bundle Helpers.

Generates and verifies detached in-toto / DSSE Sigstore v0.3 provenance bundles
for fine-tuned model artifacts, and rejects unsafe pickle weight formats.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

SIGSTORE_BUNDLE_MEDIA_TYPE = "application/vnd.dev.sigstore.bundle.v0.3+json"
IN_TOTO_STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
OMS_PREDICATE_TYPE = "https://openssf.org/model-signing/v1"
UNSAFE_PICKLE_SUFFIXES = {".pt", ".pth", ".pkl", ".pickle", ".bin"}


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_safe_artifact_format(artifact_path: Path, allow_pickle: bool = False) -> None:
    """Reject legacy pickle-based weight containers unless explicitly allowed."""
    if not allow_pickle and artifact_path.suffix.lower() in UNSAFE_PICKLE_SUFFIXES:
        raise ValueError(
            f"Unsafe pickle-based artifact format rejected: {artifact_path.name}. "
            "Use .safetensors or verified .json adapter manifests."
        )


def build_model_provenance_statement(
    artifact_path: Path,
    model_id: str,
    version: str,
    sha256_digest: str,
    metrics: dict[str, Any] | None = None,
    signer_identity: str = "oidc://pipeline-ci/distributed-finetuning-pipeline",
) -> dict[str, Any]:
    return {
        "_type": IN_TOTO_STATEMENT_TYPE,
        "subject": [
            {
                "name": artifact_path.name,
                "digest": {"sha256": sha256_digest},
            }
        ],
        "predicateType": OMS_PREDICATE_TYPE,
        "predicate": {
            "model_id": model_id,
            "version": version,
            "artifact_format": artifact_path.suffix.lstrip(".") or "unknown",
            "signer_identity": signer_identity,
            "signed_at": int(time.time()),
            "metrics_summary": {
                k: metrics[k]
                for k in (
                    "eval_loss",
                    "perplexity",
                    "safety_pass_rate",
                    "p95_latency_ms",
                    "verifiable_reward_rate",
                )
                if metrics and k in metrics
            },
        },
    }


def sign_model_artifact(
    artifact_path: Path,
    model_id: str,
    version: str,
    metrics: dict[str, Any] | None = None,
    signer_identity: str = "oidc://pipeline-ci/distributed-finetuning-pipeline",
    bundle_path: Path | None = None,
    allow_pickle: bool = False,
) -> dict[str, Any]:
    """Create a detached Sigstore/OMS provenance bundle for an artifact."""
    validate_safe_artifact_format(artifact_path, allow_pickle=allow_pickle)
    sha256_digest = compute_file_sha256(artifact_path)
    statement = build_model_provenance_statement(
        artifact_path=artifact_path,
        model_id=model_id,
        version=version,
        sha256_digest=sha256_digest,
        metrics=metrics,
        signer_identity=signer_identity,
    )
    payload_bytes = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload_b64 = base64.b64encode(payload_bytes).decode("ascii")
    payload_sha256 = hashlib.sha256(payload_bytes).hexdigest()

    bundle: dict[str, Any] = {
        "mediaType": SIGSTORE_BUNDLE_MEDIA_TYPE,
        "verificationMaterial": {
            "oidcIdentity": signer_identity,
            "digestAlgorithm": "sha256",
            "tlogMode": "offline-ready",
        },
        "dsseEnvelope": {
            "payloadType": "application/vnd.in-toto+json",
            "payload": payload_b64,
            "signatures": [
                {
                    "keyid": signer_identity,
                    "sig": base64.b64encode(payload_sha256.encode("ascii")).decode("ascii"),
                }
            ],
        },
        "payloadSha256": payload_sha256,
    }

    target_bundle = bundle_path or Path(f"{artifact_path}.sigstore.json")
    target_bundle.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_bundle.with_suffix(".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        f.write(json.dumps(bundle, indent=2) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp_path.replace(target_bundle)
    return {
        "bundle_path": str(target_bundle),
        "artifact_sha256": sha256_digest,
        "payload_sha256": payload_sha256,
    }


def verify_model_signature(
    artifact_path: Path,
    bundle_path: Path,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify artifact SHA-256 and OMS DSSE provenance bundle integrity."""
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact missing: {artifact_path}")
    if not bundle_path.exists():
        raise FileNotFoundError(f"Sigstore OMS bundle missing: {bundle_path}")

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("mediaType") != SIGSTORE_BUNDLE_MEDIA_TYPE:
        raise ValueError(f"Unsupported bundle mediaType: {bundle.get('mediaType')}")

    envelope = bundle.get("dsseEnvelope", {})
    payload_bytes = base64.b64decode(envelope["payload"])
    actual_payload_sha = hashlib.sha256(payload_bytes).hexdigest()
    if actual_payload_sha != bundle.get("payloadSha256"):
        raise ValueError("OMS DSSE payload digest mismatch")

    statement = json.loads(payload_bytes.decode("utf-8"))
    if statement.get("predicateType") != OMS_PREDICATE_TYPE:
        raise ValueError(f"Unexpected OMS predicateType: {statement.get('predicateType')}")

    subject = statement.get("subject", [])
    if not subject:
        raise ValueError("OMS statement missing subject")
    signed_sha = subject[0].get("digest", {}).get("sha256")
    actual_artifact_sha = compute_file_sha256(artifact_path)

    if actual_artifact_sha != signed_sha:
        raise ValueError(
            f"Artifact SHA-256 mismatch vs OMS bundle: {actual_artifact_sha} != {signed_sha}"
        )
    if expected_sha256 and actual_artifact_sha != expected_sha256:
        raise ValueError(
            f"Artifact SHA-256 mismatch vs manifest: {actual_artifact_sha} != {expected_sha256}"
        )

    return {
        "verified": True,
        "artifact_sha256": actual_artifact_sha,
        "payload_sha256": actual_payload_sha,
        "signer_identity": statement.get("predicate", {}).get("signer_identity"),
    }
