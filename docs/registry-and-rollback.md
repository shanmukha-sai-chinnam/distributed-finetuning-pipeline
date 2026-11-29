# Model Registry State Machine & Rollback Protocol

## State Transitions

```mermaid
stateDiagram-v2
    [*] --> CANDIDATE
    CANDIDATE --> PRODUCTION: eval_gate PASS
    CANDIDATE --> REJECTED: eval_gate FAIL
    PRODUCTION --> ARCHIVED: newer version promoted
    PRODUCTION --> ROLLED_BACK: canary regression / rollback
    ROLLED_BACK --> PRODUCTION: previous version restored
```

## Verification Gates (`registry/model_eval_gate.py`)

A candidate version is blocked from `PRODUCTION` if any invariant fails:
1. `eval_loss > max_eval_loss` (default `1.60`)
2. `perplexity > max_perplexity` (default `5.00`)
3. `safety_pass_rate < min_safety_pass_rate` (default `0.95`)
4. `p95_latency_ms > max_p95_latency_ms` (default `250.0`)
5. **RLVR Gate (optional)**: `verifiable_reward_rate < min_verifiable_reward_rate`
6. **Regression Delta**: `candidate.eval_loss - active_prod.eval_loss > 0.05`

## Provenance & Integrity (`registry/model_signing.py`)

- **Safe Serialization**: Rejects pickle-based containers (`.pt`, `.pth`, `.pkl`, `.pickle`, `.bin`) by default in favor of `.safetensors` and JSON adapter manifests to prevent arbitrary code execution on load.
- **OpenSSF Model Signing (OMS) / Sigstore v0.3**: `register_candidate` emits a detached `*.sigstore.json` DSSE/in-toto provenance bundle binding the model ID, version, OIDC signer identity, and artifact SHA-256 digest.
- **Verification on Promote & Serve**: Both `ModelRegistryStore.promote` and `pipeline/ray_serve_app.py::verify_active_adapter_integrity` verify the artifact SHA-256 and OMS bundle before serving.

## Instant Rollback (`registry/promotion_rollback.py`)

Because Ray Serve (`pipeline/ray_serve_app.py`) reads the atomic fsync-persisted manifest (`active_model_manifest.json`) and verifies immutable SHA-256 + OMS-signed adapter artifacts from MinIO/S3, rolling back swaps the active version pointer to `previous_version` in O(1) without retraining or redeploying container images.
