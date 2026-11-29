#!/usr/bin/env python3
"""Model Registry Storage Backend (Atomic Manifest, SHA-256 & Sigstore OMS Provenance)."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Protocol

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from registry.model_signing import (
    compute_file_sha256,
    sign_model_artifact,
    validate_safe_artifact_format,
    verify_model_signature,
)


class RegistryBackend(Protocol):
    def load(self) -> dict[str, Any]: ...
    def save(self, state: dict[str, Any]) -> None: ...
    def register_candidate(
        self, model_id: str, version: str, artifact_path: Path, metrics: dict[str, Any]
    ) -> dict[str, Any]: ...
    def promote(self, model_id: str, version: str) -> dict[str, Any]: ...
    def rollback(self, model_id: str, reason: str = "regression_detected") -> dict[str, Any]: ...


class ModelRegistryStore:
    """Manages versioned model manifests, SHA-256 + OMS provenance verification, and atomic rollbacks."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def load(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return {
                "model_id": None,
                "active_version": None,
                "previous_version": None,
                "status": "UNINITIALIZED",
                "versions": {},
                "audit_log": [],
            }
        return json.loads(self.manifest_path.read_text(encoding="utf-8"))

    def save(self, state: dict[str, Any]) -> None:
        tmp_path = self.manifest_path.with_suffix(".tmp")
        with tmp_path.open("w", encoding="utf-8") as f:
            f.write(json.dumps(state, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        tmp_path.replace(self.manifest_path)

    @staticmethod
    def _sha256(path: Path) -> str:
        return compute_file_sha256(path)

    @staticmethod
    def _record_audit(state: dict[str, Any], action: str, **details: Any) -> None:
        state.setdefault("audit_log", []).append({"ts": int(time.time()), "action": action, **details})

    def register_candidate(
        self,
        model_id: str,
        version: str,
        artifact_path: Path,
        metrics: dict[str, Any],
        sign_provenance: bool = True,
        allow_pickle: bool = False,
    ) -> dict[str, Any]:
        validate_safe_artifact_format(artifact_path, allow_pickle=allow_pickle)
        state = self.load()
        sha256 = self._sha256(artifact_path)
        entry: dict[str, Any] = {
            "artifact_path": str(artifact_path),
            "sha256": sha256,
            "metrics": metrics,
            "registered_at": int(time.time()),
            "stage": "CANDIDATE",
        }
        if sign_provenance:
            sig = sign_model_artifact(
                artifact_path=artifact_path,
                model_id=model_id,
                version=version,
                metrics=metrics,
                allow_pickle=allow_pickle,
            )
            entry["sigstore_bundle"] = sig["bundle_path"]
            entry["provenance_sha256"] = sig["payload_sha256"]

        state["model_id"] = model_id
        state.setdefault("versions", {})[version] = entry
        self._record_audit(state, "REGISTER", version=version, sha256=sha256)
        self.save(state)
        return state

    def verify_artifact(self, version: str) -> str:
        state = self.load()
        versions = state.get("versions", {})
        if version not in versions:
            raise KeyError(f"Version {version} is not registered.")
        entry = versions[version]
        artifact = Path(entry["artifact_path"])
        if not artifact.exists():
            raise FileNotFoundError(f"Registered artifact missing: {artifact}")
        actual_sha = self._sha256(artifact)
        if actual_sha != entry["sha256"]:
            raise ValueError(
                f"Artifact SHA-256 mismatch for {version}: expected {entry['sha256']}, got {actual_sha}"
            )
        bundle_path = entry.get("sigstore_bundle")
        if bundle_path:
            verify_model_signature(artifact, Path(bundle_path), expected_sha256=entry["sha256"])
        return actual_sha

    def promote(self, model_id: str, version: str) -> dict[str, Any]:
        state = self.load()
        versions = state.get("versions", {})
        if versions and version not in versions:
            raise KeyError(f"Version {version} is not registered for {model_id}.")
        if version in versions:
            self.verify_artifact(version)

        current = state.get("active_version")
        if current and current != version:
            state["previous_version"] = current
            state.setdefault("promotion_history", []).append(current)
            if current in versions:
                versions[current]["stage"] = "ARCHIVED"

        state["model_id"] = model_id
        state["active_version"] = version
        state["status"] = "PRODUCTION"
        state["promoted_at"] = int(time.time())
        if version in versions:
            versions[version]["stage"] = "PRODUCTION"
        self._record_audit(state, "PROMOTE", version=version, **{"from": current})
        self.save(state)
        return state

    def rollback(self, model_id: str, reason: str = "regression_detected") -> dict[str, Any]:
        state = self.load()
        previous = state.get("previous_version")
        current = state.get("active_version")
        if not previous:
            raise RuntimeError(f"No previous stable version available to roll back {model_id}.")

        versions = state.get("versions", {})
        if previous in versions:
            self.verify_artifact(previous)
        if current in versions:
            versions[current]["stage"] = "REJECTED"
        if previous in versions:
            versions[previous]["stage"] = "PRODUCTION"

        history = [v for v in state.get("promotion_history", []) if v not in {previous, current}]
        state["promotion_history"] = history
        state["active_version"] = previous
        state["previous_version"] = history[-1] if history else None
        state["status"] = "ROLLED_BACK"
        state["rolled_back_at"] = int(time.time())
        prev_bundle = versions[previous].get("sigstore_bundle") if previous in versions else None
        state["sigstore_bundle"] = prev_bundle
        state["oms_bundle_path"] = prev_bundle
        self._record_audit(state, "ROLLBACK", to=previous, reason=reason, **{"from": current})
        self.save(state)
        return state
