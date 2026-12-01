"""Check CUDA/ROCm devices and run a matrix product on every visible GPU."""

import json
import shutil
import subprocess

import torch
import torch.distributed as dist


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(
            "A GPU-enabled PyTorch build and allocated GPUs are required"
        )
    if not dist.is_nccl_available():
        raise RuntimeError("The NCCL backend (RCCL on ROCm) is required")
    devices = []
    for i in range(torch.cuda.device_count()):
        device = torch.device("cuda", i)
        x = torch.eye(32, device=device)
        torch.testing.assert_close(x @ x, x)
        torch.cuda.synchronize(device)
        devices.append(
            {
                "index": i,
                "name": torch.cuda.get_device_name(i),
                "memory_bytes": torch.cuda.get_device_properties(i).total_memory,
            }
        )
    print(
        json.dumps(
            {
                "torch": torch.__version__,
                "hip": torch.version.hip,
                "cuda": torch.version.cuda,
                "devices": devices,
            },
            indent=2,
        )
    )
    if torch.version.hip and shutil.which("rocm-smi"):
        subprocess.run(["rocm-smi", "--showproductname", "--showtopo"], check=True)
    elif not torch.version.hip and shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi", "topo", "-m"], check=True)


if __name__ == "__main__":
    main()
