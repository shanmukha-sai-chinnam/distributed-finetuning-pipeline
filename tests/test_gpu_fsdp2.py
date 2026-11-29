"""Optional real-GPU verification suite for PyTorch FSDP2 (`fully_shard` + `DTensor`)."""

from __future__ import annotations

import contextlib
import math
import socket
from collections.abc import Iterator

import pytest

from pipeline.config import PipelineConfig
from pipeline.ddp_fsdp_trainer import LoRALinearAdapter, build_fsdp2_dtensor_plan

try:
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from torch import nn
    from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None  # type: ignore[assignment]
    dist = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    DeviceMesh = None  # type: ignore[assignment,misc]
    init_device_mesh = None  # type: ignore[assignment]
    MixedPrecisionPolicy = None  # type: ignore[assignment,misc]
    fully_shard = None  # type: ignore[assignment]
    DTensor = None  # type: ignore[assignment,misc]
    _HAS_CUDA = False

requires_cuda = pytest.mark.skipif(
    not _HAS_CUDA,
    reason="CUDA GPU hardware and PyTorch with CUDA support are required",
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextlib.contextmanager
def _single_gpu_process_group() -> Iterator[torch.device]:
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    initialized_here = False
    if not dist.is_initialized():
        port = _find_free_port()
        backend = "nccl" if dist.is_nccl_available() else "gloo"
        dist.init_process_group(
            backend=backend,
            init_method=f"tcp://127.0.0.1:{port}",
            rank=0,
            world_size=1,
        )
        initialized_here = True
    try:
        yield device
    finally:
        if initialized_here and dist.is_initialized():
            dist.destroy_process_group()


if nn is not None:

    class _TwoLayerMLP(nn.Module):
        def __init__(self, hidden_dim: int = 16, out_dim: int = 8) -> None:
            super().__init__()
            self.blocks = nn.ModuleList(
                [nn.Linear(hidden_dim, hidden_dim), nn.Linear(hidden_dim, hidden_dim)]
            )
            self.head = nn.Linear(hidden_dim, out_dim)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for block in self.blocks:
                x = F.relu(block(x))
            return self.head(x)

    class _TorchLoRALinear(nn.Module):
        def __init__(self, adapter: LoRALinearAdapter) -> None:
            super().__init__()
            self.scaling = adapter.scaling
            self.w0 = nn.Parameter(
                torch.tensor(adapter.w0, dtype=torch.float32), requires_grad=False
            )
            self.lora_a = nn.Parameter(
                torch.tensor(adapter.a_mat, dtype=torch.float32), requires_grad=True
            )
            self.lora_b = nn.Parameter(
                torch.tensor(adapter.b_mat, dtype=torch.float32), requires_grad=True
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            base = F.linear(x, self.w0)
            low_rank = F.linear(F.linear(x, self.lora_a), self.lora_b)
            return base + self.scaling * low_rank


@pytest.mark.gpu
@requires_cuda
def test_fsdp2_fully_shard_device_mesh_and_dtensor_sharding() -> None:
    cfg = PipelineConfig(num_workers=1, use_gpu=True)
    plan = build_fsdp2_dtensor_plan(cfg)
    assert plan["api"] == "torch.distributed.fsdp.fully_shard"
    assert plan["tensor_abstraction"] == "DTensor"

    with _single_gpu_process_group() as device:
        mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp_shard",))
        assert isinstance(mesh, DeviceMesh)
        assert mesh.device_type == "cuda"
        assert mesh.shape == (1,)

        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )
        model = _TwoLayerMLP().to(device)
        for block in model.blocks:
            fully_shard(block, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)

        params = list(model.parameters())
        assert params
        for param in params:
            assert isinstance(param, DTensor)
            assert param.device_mesh == mesh

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        optimizer.zero_grad()
        x = torch.randn(4, 16, device=device)
        target = torch.randn(4, 8, device=device)
        loss = F.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()
        assert math.isfinite(float(loss.item()))


@pytest.mark.gpu
@requires_cuda
def test_fsdp2_bf16_lora_step_parity() -> None:
    d_in, d_out, rank, scaling = 16, 8, 4, 2.0
    lr = 0.05
    max_grad_norm = 1.0

    ref_adapter = LoRALinearAdapter(
        d_in=d_in, d_out=d_out, rank=rank, scaling=scaling, seed=42
    )
    x_list = [((i % 5) - 2) * 0.15 for i in range(d_in)]
    y_list = [((i % 3) - 1) * 0.25 for i in range(d_out)]

    with _single_gpu_process_group() as device:
        mesh = init_device_mesh("cuda", (1,), mesh_dim_names=("dp_shard",))
        mp_policy = MixedPrecisionPolicy(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
        )

        module = _TorchLoRALinear(ref_adapter).to(device)
        fully_shard(module, mesh=mesh, mp_policy=mp_policy, reshard_after_forward=True)

        assert module.w0.requires_grad is False
        assert isinstance(module.lora_a, DTensor) and module.lora_a.requires_grad is True
        assert isinstance(module.lora_b, DTensor) and module.lora_b.requires_grad is True

        optimizer = torch.optim.SGD(
            [p for p in module.parameters() if p.requires_grad], lr=lr
        )
        x_tensor = torch.tensor(x_list, dtype=torch.float32, device=device)
        y_tensor = torch.tensor(y_list, dtype=torch.float32, device=device)

        for _ in range(2):
            ref_loss, _ = ref_adapter.step(
                x_list, y_list, lr=lr, max_grad_norm=max_grad_norm
            )
            optimizer.zero_grad()
            pred = module(x_tensor)
            loss = F.mse_loss(pred.float(), y_tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in module.parameters() if p.requires_grad],
                max_norm=max_grad_norm,
            )
            optimizer.step()

            assert math.isclose(float(loss.item()), ref_loss, rel_tol=2e-2, abs_tol=2e-2)

        with torch.no_grad():
            torch_post_pred = module(x_tensor).float().cpu()
        ref_post_pred, _ = ref_adapter.forward(x_list)
        assert torch.allclose(
            torch_post_pred,
            torch.tensor(ref_post_pred, dtype=torch.float32),
            atol=2e-2,
            rtol=2e-2,
        )
