"""Megatron-style linear shards for a replicated loss.

Column-parallel inputs need a gradient sum across shards. Row-parallel
outputs need a forward sum but an identity backward: every rank already
computes the same full loss. A generic autograd all-reduce would sum that
replicated gradient again and change the optimizer update.
"""

import torch
import torch.distributed as dist
from torch import nn


class _CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad)
        return grad


class _ReduceFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        result = x.clone()
        dist.all_reduce(result)
        return result

    @staticmethod
    def backward(ctx, grad):
        return grad


class _GatherFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.rank = dist.get_rank()
        ctx.world_size = dist.get_world_size()
        parts = [torch.empty_like(x) for _ in range(ctx.world_size)]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts, dim=-1)

    @staticmethod
    def backward(ctx, grad):
        return grad.chunk(ctx.world_size, dim=-1)[ctx.rank].contiguous()


class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, gather_output: bool = True):
        super().__init__()
        self.world_size = dist.get_world_size()
        if out_features % self.world_size:
            raise ValueError("TP degree must divide out_features")
        self.in_features = in_features
        self.out_features = out_features
        self.out_per_rank = out_features // self.world_size
        self.gather_output = gather_output
        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_local = torch.matmul(_CopyToTP.apply(x), self.weight.t())
        return _GatherFromTP.apply(y_local) if self.gather_output else y_local


class RowParallelLinear(nn.Module):
    def __init__(
        self, in_features: int, out_features: int, input_is_parallel: bool = True
    ):
        super().__init__()
        self.world_size = dist.get_world_size()
        self.rank = dist.get_rank()
        if in_features % self.world_size:
            raise ValueError("TP degree must divide in_features")
        self.in_features = in_features
        self.out_features = out_features
        self.in_per_rank = in_features // self.world_size
        self.input_is_parallel = input_is_parallel
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_rank))
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.input_is_parallel:
            # The replicated input needs the gradients of every input shard.
            x = _CopyToTP.apply(x)
            start = self.rank * self.in_per_rank
            x = x[..., start : start + self.in_per_rank]
        return _ReduceFromTP.apply(torch.matmul(x, self.weight.t()))
