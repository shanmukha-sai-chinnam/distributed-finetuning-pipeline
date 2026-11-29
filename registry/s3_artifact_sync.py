#!/usr/bin/env python3
"""MinIO / S3 Artifact Sync with SHA-256 Integrity Verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

import boto3


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_verified_artifact(
    local_path: Path,
    bucket: str,
    key: str,
    endpoint_url: str | None = None,
) -> dict[str, str]:
    digest = file_sha256(local_path)
    s3 = boto3.client("s3", endpoint_url=endpoint_url)
    s3.upload_file(
        str(local_path),
        bucket,
        key,
        ExtraArgs={"Metadata": {"sha256": digest}},
    )
    return {"uri": f"s3://{bucket}/{key}", "sha256": digest}


def download_verified_artifact(
    bucket: str,
    key: str,
    dest_path: Path,
    expected_sha256: str | None = None,
    endpoint_url: str | None = None,
) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", endpoint_url=endpoint_url)
    s3.download_file(bucket, key, str(dest_path))
    actual = file_sha256(dest_path)
    if expected_sha256 and actual != expected_sha256:
        dest_path.unlink(missing_ok=True)
        raise ValueError(f"Checksum mismatch for s3://{bucket}/{key}: {actual} != {expected_sha256}")
    return dest_path
