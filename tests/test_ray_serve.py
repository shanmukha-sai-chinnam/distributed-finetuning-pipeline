import json
import sys
from pathlib import Path

import pytest

from pipeline.orchestrator import main as orchestrator_main
from pipeline.orchestrator import run_end_to_end
from pipeline.ray_serve_app import load_active_adapter_metadata, verify_active_adapter_integrity
from registry.model_signing import verify_model_signature


def test_ray_serve_fallback_when_manifest_missing(tmp_path: Path):
    missing_manifest = tmp_path / "registry" / "active_model_manifest.json"
    meta = load_active_adapter_metadata(missing_manifest)
    assert meta == {
        "model_id": "base-model",
        "active_version": "v1.0.0",
        "status": "FALLBACK",
    }

    integrity = verify_active_adapter_integrity(missing_manifest)
    assert integrity["status"] == "FALLBACK"
    assert integrity["integrity_verified"] is False
    assert integrity["oms_verified"] is False


def test_ray_serve_integrity_and_tamper_detection(tmp_path: Path):
    res = run_end_to_end(
        workdir=tmp_path,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        version="v1.1.0",
        workers=2,
        use_gpu=False,
        mode="sft",
    )
    assert res["outcome"] == "PROMOTED"
    assert res["oms_bundle_path"] is not None

    manifest_path = Path(res["manifest_path"])
    artifact_path = Path(res["metrics"]["adapter_artifact"])
    bundle_path = Path(res["oms_bundle_path"])
    assert manifest_path.exists()
    assert artifact_path.exists()
    assert bundle_path.exists()

    manifest = load_active_adapter_metadata(manifest_path)
    assert manifest["sigstore_bundle"] == str(bundle_path)
    assert manifest["versions"]["v1.1.0"]["sigstore_bundle"] == str(bundle_path)

    verified = verify_active_adapter_integrity(manifest_path)
    assert verified["integrity_verified"] is True
    assert verified["oms_verified"] is True
    assert verified["verified_sha256"] == res["metrics"]["artifact_sha256"]

    oms_check = verify_model_signature(
        artifact_path=artifact_path,
        bundle_path=bundle_path,
        expected_sha256=verified["verified_sha256"],
    )
    assert oms_check["verified"] is True

    # Tampering the artifact on disk must be rejected
    original_bytes = artifact_path.read_bytes()
    artifact_path.write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_active_adapter_integrity(manifest_path)

    # Restore artifact, tamper OMS bundle payload digest -> must also be rejected
    artifact_path.write_bytes(original_bytes)
    bundle_data = json.loads(bundle_path.read_text(encoding="utf-8"))
    bundle_data["payloadSha256"] = "0" * 64
    bundle_path.write_text(json.dumps(bundle_data, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="OMS DSSE payload digest mismatch"):
        verify_active_adapter_integrity(manifest_path)


def test_orchestrator_grpo_rlvr_end_to_end_and_gate(tmp_path: Path):
    res = run_end_to_end(
        workdir=tmp_path,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        version="v2.0.0-grpo",
        workers=2,
        use_gpu=False,
        mode="grpo",
    )
    assert res["mode"] == "grpo"
    assert res["outcome"] == "PROMOTED"
    assert res["gate_passed"] is True
    assert res["active_version"] == "v2.0.0-grpo"
    assert res["oms_bundle_path"] is not None

    metrics = res["metrics"]
    assert metrics["mode"] == "grpo"
    assert 0.75 <= metrics["verifiable_reward_rate"] <= 1.0
    grpo = metrics["grpo_rlvr"]
    assert metrics["verifiable_reward_rate"] > grpo["initial_verifiable_reward_rate"]
    assert grpo["post_update_loss"]["total_loss"] < grpo["pre_update_loss"]["total_loss"]

    artifact_payload = json.loads(Path(metrics["adapter_artifact"]).read_text(encoding="utf-8"))
    assert artifact_payload["post_training"]["mode"] == "grpo"
    assert artifact_payload["post_training"]["verifiable_reward_rate"] == metrics["verifiable_reward_rate"]

    served = verify_active_adapter_integrity(Path(res["manifest_path"]))
    assert served["integrity_verified"] is True
    assert served["oms_verified"] is True
    assert served["active_version"] == "v2.0.0-grpo"

    # Strict RLVR threshold must reject candidate without promoting or signing
    res_fail = run_end_to_end(
        workdir=tmp_path,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        version="v2.1.0-grpo",
        workers=2,
        use_gpu=False,
        mode="grpo",
        min_verifiable_reward_rate=0.99,
    )
    assert res_fail["outcome"] == "REJECTED"
    assert res_fail["gate_passed"] is False
    assert any("verifiable_reward_rate" in reason for reason in res_fail["gate_reasons"])
    assert res_fail["oms_bundle_path"] is None
    assert res_fail["active_version"] == "v2.0.0-grpo"


def test_orchestrator_cli_mode_grpo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "orchestrator.py",
            "--workdir",
            str(tmp_path / "cli-run"),
            "--version",
            "v2.2.0-cli",
            "--mode",
            "grpo",
        ],
    )
    orchestrator_main()
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "grpo"
    assert out["outcome"] == "PROMOTED"
    assert out["metrics"]["verifiable_reward_rate"] >= 0.75
    assert Path(out["oms_bundle_path"]).exists()
