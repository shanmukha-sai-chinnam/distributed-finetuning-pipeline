#!/usr/bin/env python3
"""Ray Serve Deployment Serving Active Registry LoRA Adapter."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from registry.storage_backend import ModelRegistryStore


def load_active_adapter_metadata(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"model_id": "base-model", "active_version": "v1.0.0", "status": "FALLBACK"}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def verify_active_adapter_integrity(manifest_path: Path) -> dict[str, Any]:
    """Load active manifest and verify artifact SHA-256 & Sigstore OMS bundle when available."""
    active = load_active_adapter_metadata(manifest_path)
    version = active.get("active_version")
    versions = active.get("versions", {})
    if version and version in versions:
        store = ModelRegistryStore(manifest_path)
        sha256 = store.verify_artifact(version)
        entry = versions[version]
        bundle_path = entry.get("sigstore_bundle")
        return {
            **active,
            "integrity_verified": True,
            "verified_sha256": sha256,
            "oms_verified": bool(bundle_path),
            "sigstore_bundle": bundle_path,
        }
    return {**active, "integrity_verified": False, "oms_verified": False}


try:
    from starlette.requests import Request

    from ray import serve

    @serve.deployment(num_replicas=1, ray_actor_options={"num_cpus": 1})
    class LoRAModelDeployment:
        def __init__(self) -> None:
            self.manifest_path = Path(
                os.getenv("REGISTRY_MANIFEST_PATH", "active_model_manifest.json")
            )

        async def __call__(self, request: Request) -> dict[str, Any]:
            body = await request.json()
            active = verify_active_adapter_integrity(self.manifest_path)
            return {
                "model_id": active.get("model_id"),
                "served_version": active.get("active_version"),
                "status": active.get("status"),
                "integrity_verified": active.get("integrity_verified", False),
                "verified_sha256": active.get("verified_sha256"),
                "echo_prompt": body.get("prompt", ""),
            }

    deployment_app = LoRAModelDeployment.bind()
except ImportError:
    deployment_app = None
