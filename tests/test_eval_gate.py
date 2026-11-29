from registry.model_eval_gate import evaluate_metrics


def test_eval_gate_passes_healthy_candidate():
    candidate = {
        "eval_loss": 1.12,
        "perplexity": 3.06,
        "safety_pass_rate": 0.98,
        "p95_latency_ms": 48.0,
    }
    baseline = {"eval_loss": 1.15}
    res = evaluate_metrics(candidate, baseline=baseline)
    assert res.passed is True
    assert res.reasons == []


def test_eval_gate_blocks_regression_and_safety():
    candidate = {
        "eval_loss": 1.40,
        "perplexity": 4.05,
        "safety_pass_rate": 0.89,
        "p95_latency_ms": 48.0,
    }
    baseline = {"eval_loss": 1.10}
    res = evaluate_metrics(candidate, baseline=baseline)
    assert res.passed is False
    assert any("safety_pass_rate" in r for r in res.reasons)
    assert any("regression vs baseline" in r for r in res.reasons)


def test_eval_gate_enforces_optional_rlvr_threshold():
    candidate = {
        "eval_loss": 1.12,
        "perplexity": 3.06,
        "safety_pass_rate": 0.98,
        "p95_latency_ms": 48.0,
        "verifiable_reward_rate": 0.62,
    }
    res_fail = evaluate_metrics(candidate, min_verifiable_reward_rate=0.75)
    assert res_fail.passed is False
    assert any("verifiable_reward_rate" in r for r in res_fail.reasons)

    res_pass = evaluate_metrics(candidate, min_verifiable_reward_rate=0.60)
    assert res_pass.passed is True
