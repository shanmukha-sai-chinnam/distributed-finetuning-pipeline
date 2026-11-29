# PyTorch FSDP & LoRA / QLoRA Mechanics

## 1. DDP vs FSDP (ZeRO-3) Memory Scaling

For a model with $\Psi$ parameters trained with mixed-precision AdamW (`bf16` weights + `fp32` master weights + `fp32` momentum + `fp32` variance):

- **Model weights (`bf16`)**: $2\Psi$ bytes
- **Gradients (`bf16`)**: $2\Psi$ bytes
- **Optimizer states (`fp32` master + $m, v$)**: $12\Psi$ bytes
- **Total static state**: $16\Psi$ bytes (~128 GiB for an 8B model before activations)

**Standard DDP** replicates all $16\Psi$ bytes on every GPU.  
**FSDP (`ShardingStrategy.FULL_SHARD`)** partitions parameters, gradients, and optimizer states evenly across $N$ workers ($16\Psi / N$ per GPU):
1. Before each FSDP module forward pass, ranks execute `AllGather` to materialize full parameters for that block only.
2. Immediately after the block forward finishes, un-owned shards are freed.
3. During backward, `AllGather` reconstructs weights for gradient computation, followed by `ReduceScatter` to synchronize and discard non-owned gradient shards.

Setting `use_orig_params: true` is mandatory in FSDP1 when pairing with PEFT/LoRA so PyTorch can track frozen base parameters (`requires_grad=False`) separately from trainable adapter parameters (`requires_grad=True`).

### PyTorch FSDP2 (`fully_shard` + `DTensor` + `DeviceMesh`)

Modern PyTorch training (2.6+ / TorchTitan) replaces FSDP1 `FlatParameter` wrappers with **FSDP2** (`torch.distributed.fsdp`):
- **Per-Parameter `DTensor` Sharding**: Calling `fully_shard(block, mesh=dp_mesh)` bottom-up converts each parameter tensor in-place into a `DTensor` (`Shard(0)`), eliminating `FlatParameter` memory padding and `use_orig_params` hacks.
- **Explicit Policies**: Precision and offloading are configured cleanly via `MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)` and `CPUOffloadPolicy(pin_memory=True)` (implemented in `pipeline/ddp_fsdp_trainer.py::build_fsdp2_dtensor_plan`).
- **FP8 & OCP MXFP8 Mixed Precision**: On H100 (`FP8` tensorwise/rowwise via `torchao.float8.Float8LinearConfig`) and Blackwell/MI355X (`MXFP8` microscaling with 1 `E8M0` scale factor per 32 consecutive elements via `MXFP8LinearConverter` and `MXFP8GroupedExpertsConverter`), weight and activation footprints drop ~2x (`pipeline/memory_estimator.py`).
- **Composable N-D `DeviceMesh`**: FSDP2 shards cleanly across multi-dimensional meshes `(dp_shard, cp, tp, ep, pp)` with deterministic `reshard_after_forward` control and native `torch.compile` compatibility.

## 2. LoRA & QLoRA Parameter Compression

For a frozen linear projection $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, LoRA injects two trainable low-rank matrices $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and $B \in \mathbb{R}^{d_{\text{out}} \times r}$ with $r \ll \min(d_{\text{in}}, d_{\text{out}})$:

$$h = W_0 x + \frac{\alpha}{r} B A x$$

- $A$ is initialized from $\mathcal{N}(0, \sigma^2)$; $B$ is initialized to $0$ so $\Delta W = 0$ at step 0.
- With $r=16, \alpha=32$ targeting `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj` on Llama-3.1-8B, trainable parameters drop from `8.03B` to `~35M` (`0.43%`), shrinking optimizer state memory from `96 GiB` to `<0.5 GiB`.
- **QLoRA** additionally quantizes $W_0$ to 4-bit NormalFloat (`NF4`) with double quantization and paged AdamW optimizers.
