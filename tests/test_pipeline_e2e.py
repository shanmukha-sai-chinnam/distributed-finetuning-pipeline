from pathlib import Path

import pytest

from pipeline.orchestrator import run_end_to_end
from pipeline.ray_serve_app import verify_active_adapter_integrity
from registry.storage_backend import ModelRegistryStore


def test_end_to_end_pipeline_promote_and_rollback(tmp_path: Path):
    # 1. Run full pipeline for v1.1.0 -> should pass evaluation gate and promote
    res_v1 = run_end_to_end(
        workdir=tmp_path,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        version="v1.1.0",
        workers=2,
        use_gpu=False,
        max_eval_loss=2.0,
    )
    assert res_v1["outcome"] == "PROMOTED"
    assert res_v1["gate_passed"] is True
    assert res_v1["active_version"] == "v1.1.0"
    artifact_v1 = Path(res_v1["metrics"]["adapter_artifact"])
    assert artifact_v1.exists()
    assert Path(f"{artifact_v1}.sigstore.json").exists()

    # Ray Serve integrity verifier must validate SHA-256 + OMS bundle
    manifest_path = tmp_path / "registry" / "active_model_manifest.json"
    served = verify_active_adapter_integrity(manifest_path)
    assert served["integrity_verified"] is True
    assert served["active_version"] == "v1.1.0"

    # 2. Run pipeline for v1.2.0 -> should promote and set v1.1.0 as previous_version
    res_v2 = run_end_to_end(
        workdir=tmp_path,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        version="v1.2.0",
        workers=2,
        use_gpu=False,
        max_eval_loss=2.0,
    )
    assert res_v2["outcome"] == "PROMOTED"
    assert res_v2["active_version"] == "v1.2.0"

    # 3. Trigger explicit rollback -> must revert to v1.1.0
    store = ModelRegistryStore(manifest_path)
    rolled = store.rollback("meta-llama/Llama-3.1-8B-Instruct", reason="canary_latency_spike")
    assert rolled["active_version"] == "v1.1.0"
    assert rolled["status"] == "ROLLED_BACK"
    assert rolled["audit_log"][-1]["action"] == "ROLLBACK"

    # 4. Run v1.3.0 with impossible eval_loss threshold -> must be rejected / not promoted
    res_v3 = run_end_to_end(
        workdir=tmp_path,
        model_id="meta-llama/Llama-3.1-8B-Instruct",
        version="v1.3.0",
        workers=2,
        use_gpu=False,
        max_eval_loss=0.10,
    )
    assert res_v3["gate_passed"] is False
    assert res_v3["active_version"] == "v1.1.0"

    # 5. Tampered candidate artifact must be blocked from promotion
    tampered_path = tmp_path / "artifacts" / "v1.4.0" / "lora_adapter.json"
    tampered_path.parent.mkdir(parents=True, exist_ok=True)
    tampered_path.write_text('{"weights": "clean"}', encoding="utf-8")
    store.register_candidate("meta-llama/Llama-3.1-8B-Instruct", "v1.4.0", tampered_path, {"eval_loss": 0.8})
    tampered_path.write_text('{"weights": "corrupted"}', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.promote("meta-llama/Llama-3.1-8B-Instruct", "v1.4.0")

    # 6. Unsafe pickle-based weight containers must be rejected
    pickle_path = tmp_path / "artifacts" / "v1.5.0" / "model.pt"
    pickle_path.parent.mkdir(parents=True, exist_ok=True)
    pickle_path.write_bytes(b"pickle")
    with pytest.raises(ValueError, match="Unsafe pickle-based artifact format"):
        store.register_candidate("meta-llama/Llama-3.1-8B-Instruct", "v1.5.0", pickle_path, {"eval_loss": 0.8})
