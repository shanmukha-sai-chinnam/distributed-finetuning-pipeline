from pipeline.config import ParallelismConfig, PipelineConfig, PostTrainingConfig
from pipeline.grpo_rlvr import (
    build_verl_hybrid_engine_spec,
    compute_grpo_group_advantages,
    grpo_clipped_surrogate_loss,
    verify_json_schema,
    verify_numeric_answer,
    verify_test_assertions,
)


def test_rlvr_verifiers():
    num_ok = verify_numeric_answer("Step 1... therefore \\boxed{42.5}", expected=42.5)
    assert num_ok.passed is True
    assert num_ok.reward == 1.0

    num_bad = verify_numeric_answer("The answer is 10", expected=42.5)
    assert num_bad.passed is False
    assert num_bad.reward == 0.0

    json_ok = verify_json_schema('```json\n{"status": "ok", "score": 1}\n```', {"status", "score"})
    assert json_ok.passed is True

    json_bad = verify_json_schema('{"status": "ok"}', {"status", "score"})
    assert json_bad.passed is False

    assert_res = verify_test_assertions(
        "def add(a, b): return a + b",
        [lambda s: "def add" in s, lambda s: "return a + b" in s],
    )
    assert assert_res.passed is True
    assert assert_res.reward == 1.0


def test_grpo_advantages_surrogate_and_verl_spec():
    advs = compute_grpo_group_advantages([1.0, 0.0, 1.0, 0.0])
    assert abs(sum(advs)) < 1e-6
    assert advs[0] > 0.0 and advs[1] < 0.0

    flat = compute_grpo_group_advantages([1.0, 1.0, 1.0])
    assert flat == [0.0, 0.0, 0.0]

    loss = grpo_clipped_surrogate_loss(
        logprobs_new=[-1.0, -2.0],
        logprobs_old=[-1.1, -1.9],
        logprobs_ref=[-1.2, -2.1],
        advantages=[1.0, -1.0],
        clip_eps=0.2,
        kl_coef=0.04,
    )
    assert loss["kl_divergence"] >= 0.0
    assert "total_loss" in loss

    cfg = PipelineConfig(
        num_workers=8,
        parallelism=ParallelismConfig(tp_size=2),
        post_training=PostTrainingConfig(method="grpo", group_size=8),
    )
    spec = build_verl_hybrid_engine_spec(cfg)
    assert spec["framework"] == "verl-hybrid-engine"
    assert spec["algorithm"]["critic_enabled"] is False
    assert spec["rollout_actor"]["engine"] == "vllm_v1"
