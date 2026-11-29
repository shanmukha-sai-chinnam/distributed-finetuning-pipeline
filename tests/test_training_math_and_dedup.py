import pytest

from ingestion.fuzzy_dedup import deduplicate_and_filter_contamination
from ingestion.sequence_packer import pack_sequences
from pipeline.memory_estimator import compare_strategies, estimate_training_memory_gib


def test_fuzzy_dedup_and_benchmark_contamination():
    records = [
        {"id": "1", "text": "Explain how PyTorch FSDP partitions model parameters across GPUs using ZeRO stage three."},
        {"id": "2", "text": "Explain how PyTorch FSDP partitions model parameters across GPUs using ZeRO stage 3."},
        {"id": "3", "text": "Configure KEDA ScaledObject to trigger horizontal scaling on vllm waiting queue depth."},
        {"id": "4", "text": "Describe the Roofline model ridge point arithmetic intensity for H100 SXM Tensor Cores."},
    ]
    eval_prompts = [
        "Describe the Roofline model ridge point arithmetic intensity on H100 SXM Tensor Cores."
    ]
    kept, stats = deduplicate_and_filter_contamination(
        records, eval_prompts=eval_prompts, similarity_threshold=0.55
    )
    assert stats["contaminated_removed"] == 1
    assert stats["fuzzy_duplicates_removed"] == 1
    assert len(kept) == 2
    assert {r["id"] for r in kept} == {"1", "3"}


def test_fsdp_and_qlora_memory_scaling():
    ddp = estimate_training_memory_gib(params_b=8.03, dp_size=8, zero_stage=0, lora_trainable_frac=1.0)
    fsdp = estimate_training_memory_gib(params_b=8.03, dp_size=8, zero_stage=3, lora_trainable_frac=1.0)
    qlora = estimate_training_memory_gib(
        params_b=8.03, dp_size=1, zero_stage=0, lora_trainable_frac=0.005, qlora_nf4=True
    )

    assert ddp.total_per_gpu_gib > 100.0
    assert fsdp.total_per_gpu_gib < 20.0
    assert qlora.weights_gib < 5.0
    assert qlora.total_per_gpu_gib < 8.0


def test_flash_attention_sequence_packer():
    seqs = [[101, 102, 103], [201, 202, 203, 204, 205], [301, 302], [401, 402, 403, 404, 405, 406]]
    chunks, stats = pack_sequences(seqs, max_seq_len=8, pad_token_id=0)
    assert stats.packed_chunks == 2
    assert stats.packing_efficiency == 1.0
    assert stats.naive_padded_tokens == 32
    for chunk in chunks:
        assert len(chunk.token_ids) == 8
        assert chunk.cu_seqlens[0] == 0
        assert chunk.cu_seqlens[-1] <= 8


def test_memory_estimator_validation_and_compare_strategies():
    with pytest.raises(ValueError):
        estimate_training_memory_gib(params_b=-1.0)
    with pytest.raises(ValueError):
        estimate_training_memory_gib(lora_trainable_frac=1.5)

    rows = compare_strategies(params_b=8.03, dp_size=8)
    assert len(rows) == 6
    by_name = {r["strategy"]: r for r in rows}
    assert by_name["ddp-bf16-full"]["fits_80gb_h100"] is False
    assert by_name["fsdp-zero3-lora"]["fits_80gb_h100"] is True
    assert by_name["qlora-nf4-single-gpu"]["fits_80gb_h100"] is True


def test_fsdp2_nd_mesh_mxfp8_and_cp_memory():
    from pipeline.config import FSDPConfig, ParallelismConfig, PipelineConfig
    from pipeline.ddp_fsdp_trainer import build_fsdp2_dtensor_plan

    cfg = PipelineConfig(
        num_workers=16,
        fsdp=FSDPConfig(mixed_precision="mxfp8", cpu_offload=True),
        parallelism=ParallelismConfig(tp_size=2, cp_size=2, ep_size=4, cp_comm_mode="alltoall"),
    )
    plan = build_fsdp2_dtensor_plan(cfg)
    assert plan["api"] == "torch.distributed.fsdp.fully_shard"
    assert plan["device_mesh"]["dims"] == ["dp_shard", "cp", "tp", "ep"]
    assert plan["device_mesh"]["shape"] == [4, 2, 2, 4]
    assert plan["quantization"]["format"] == "MXFP8"
    assert plan["quantization"]["block_size"] == 32
    assert plan["offload_policy"]["class"] == "CPUOffloadPolicy"
    assert plan["attention"]["backend"] == "flex_attention"

    bf16_est = estimate_training_memory_gib(params_b=8.03, dp_size=8, cp_size=1, precision="bf16")
    mxfp8_cp_est = estimate_training_memory_gib(params_b=8.03, dp_size=8, cp_size=4, precision="mxfp8")
    assert mxfp8_cp_est.weights_gib < bf16_est.weights_gib
    assert mxfp8_cp_est.activations_gib < bf16_est.activations_gib


def test_sequence_packer_position_and_document_ids_and_ngram_decontam():
    seqs = [[10, 11, 12], [20, 21]]
    chunks, _ = pack_sequences(seqs, max_seq_len=7, pad_token_id=0)
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.max_seqlen == 3
    assert chunk.position_ids == [0, 1, 2, 0, 1, 0, 0]
    assert chunk.document_ids == [0, 0, 0, 1, 1, -1, -1]

    records = [
        {
            "id": "leak",
            "text": "Unrelated prefix text. "
            "Compute the exact FSDP2 DTensor sharded tensor stride across NVLink domains. "
            "More unrelated suffix text padding out the document length significantly.",
        },
        {"id": "clean", "text": "Configure MinIO bucket lifecycle policies for checkpoint retention."},
    ]
    eval_prompts = ["Compute the exact FSDP2 DTensor sharded tensor stride across NVLink domains."]
    kept, stats = deduplicate_and_filter_contamination(
        records, eval_prompts=eval_prompts, similarity_threshold=0.95, ngram_decontam_n=6
    )
    assert stats["contaminated_removed"] == 1
    assert [r["id"] for r in kept] == ["clean"]
