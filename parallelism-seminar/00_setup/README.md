# Part 0 — Environment & setup

Verify your multi-GPU node is ready before running anything.

## What happens here

- Check GPU count, NCCL/RCCL availability, and inter-GPU topology (NVLink/Infinity Fabric/PCIe)
- Understand the distributed boilerplate: `RANK`, `WORLD_SIZE`, `LOCAL_RANK`
- Import `dist_utils` — the shared helper every later script relies on

## Files

| File              | Purpose                                                           |
| ----------------- | ----------------------------------------------------------------- |
| `env_check.ipynb` | Run the cells to verify GPUs, NCCL, topology                      |
| `dist_utils.py`   | `setup_dist()` / `cleanup_dist()` / `is_main()` / `print_rank0()` |
| `conf_utils.py`   | `load_config()` — loads `conf/config.yaml` via Hydra Compose API  |
| `launch.sh`       | Thin wrapper: `./launch.sh <NGPUS> <script.py> [overrides...]`    |

## Commands

```bash
# Open the notebook
jupyter notebook env_check.ipynb

# Or just check from the terminal
python -c "import torch; print(torch.cuda.device_count())"
python 00_setup/env_check.py
# Optional on AMD: rocm-smi --showtopo
# Optional on NVIDIA: nvidia-smi topo -m
```

`env_check.py` runs a matrix multiplication on each GPU and reports the PyTorch,
HIP/CUDA, device name, and VRAM details. `verify.sh` runs the complete seminar
with individual logs and exit codes; see the root README.
