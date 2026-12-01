"""Compare manual TP forward, every gradient, and an SGD step with the full model.

Run with torchrun on 2 or 4 GPUs, or pass --cpu for a local Gloo check.
"""

import sys
from pathlib import Path

import torch
import torch.distributed as dist

ROOT = Path(__file__).resolve().parents[1]
for part in ("00_setup", "01_baseline", "03_tensor_parallel"):
    sys.path.insert(0, str(ROOT / part))

from dist_utils import cleanup_dist, setup_dist
from model import ModelConfig, TinyTransformer
from train_tp_manual import build_tp_model


def main():
    if "--cpu" in sys.argv:
        dist.init_process_group("gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device("cpu")
    else:
        rank, world, local = setup_dist()
        device = torch.device("cuda", local)
    torch.manual_seed(123)
    cfg = ModelConfig(vocab_size=64, block_size=8, n_layer=2, n_head=4, d_model=32)
    reference = TinyTransformer(cfg).to(device)
    torch.manual_seed(123)
    parallel = build_tp_model(cfg).to(device)
    x = torch.arange(16, device=device).reshape(2, 8) % cfg.vocab_size
    y = (x + 1) % cfg.vocab_size
    ref_logits, ref_loss = reference(x, y)
    tp_logits, tp_loss = parallel(x, y)
    torch.testing.assert_close(tp_logits, ref_logits, atol=2e-5, rtol=2e-4)
    ref_loss.backward()
    tp_loss.backward()
    for name, param in parallel.named_parameters():
        ref = dict(reference.named_parameters())[name]
        expected = ref.grad
        if name.endswith("mlp.fc1.weight"):
            expected = expected.chunk(world, dim=0)[rank]
        elif name.endswith("mlp.fc2.weight"):
            expected = expected.chunk(world, dim=1)[rank]
        torch.testing.assert_close(param.grad, expected, atol=2e-5, rtol=2e-4, msg=name)
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    torch.optim.SGD(parallel.parameters(), lr=0.1).step()
    torch.testing.assert_close(parallel(x)[0], reference(x)[0], atol=2e-5, rtol=2e-4)
    if rank == 0:
        print(
            f"PASS manual TP parity on {world} ranks ({device.type}): logits, all gradients, SGD step"
        )
    cleanup_dist()


if __name__ == "__main__":
    main()
