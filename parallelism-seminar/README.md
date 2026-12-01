# Distributed Training Parallelism Seminar

Hands-on seminar on the three core parallelism strategies for training
neural networks across multiple GPUs: **data parallel**, **tensor
parallel**, and **pipeline parallel**.

## Requirements

- One node with 4 AMD Instinct MI100 GPUs (32 GiB each), or 2+ NVIDIA GPUs
- Python 3.10+
- PyTorch >= 2.4 with ROCm support for MI100 (`gfx908`), or a CUDA build for NVIDIA
- NCCL backend support (implemented by RCCL on AMD)

```bash
python -m venv mlops
source mlops/bin/activate
# First install a GPU-enabled PyTorch wheel matching your driver/runtime.
# Example for a compatible ROCm 6.3 image:
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/rocm6.3
pip install -r requirements.txt
python 00_setup/env_check.py
```

## Configuration

All hyperparameters live in `conf/config.yaml` and can be overridden from
the CLI via Hydra:

```bash
./00_setup/launch.sh 2 02_data_parallel/train_ddp.py train.batch_size=32 model.n_layer=12
```

## Layout

| Directory / File        | Topic                                       | Key command                                                    |
| ----------------------- | ------------------------------------------- | -------------------------------------------------------------- |
| `00_setup/`             | Env check, shared utils, launcher           | `jupyter notebook 00_setup/env_check.ipynb`                    |
| `01_baseline/`          | Single-GPU reference numbers                | `python 01_baseline/train.py`                                  |
| `02_data_parallel/`     | DDP and FSDP                                | `./00_setup/launch.sh 2 02_data_parallel/train_ddp.py`         |
| `03_tensor_parallel/`   | Megatron-style column/row parallel, DTensor | `./00_setup/launch.sh 2 03_tensor_parallel/train_tp_manual.py` |
| `04_pipeline_parallel/` | AFAB vs 1F1B schedules                      | `./00_setup/launch.sh 2 04_pipeline_parallel/train_pp_afab.py` |
| `SUMMARY.md`            | Decision flowchart, strategy comparison     | —                                                              |
| `metrics.csv`           | Results from all parts (append-only)        | `column -s, -t metrics.csv`                                    |

Every part imports the same `TinyTransformer` from `01_baseline/model.py` —
students read only the parallelism diff, not a re-implementation of the model.

Each subdirectory has its own `README.md` with detailed instructions.

## AMD MI100 and ROCm

PyTorch uses `torch.cuda`, `device="cuda"`, the `"nccl"` distributed backend,
and a CUDA device mesh on both NVIDIA and AMD. On AMD these APIs use HIP and
RCCL; changing them to `"hip"` or `"rccl"` is incorrect. Use `rocm-smi`
instead of `nvidia-smi` to inspect AMD devices. MI100 uses FP32 here; these
scripts do not require BF16 or NVIDIA-only libraries.

Allocate four MI100 GPUs on one node through Training, with sufficient host
RAM and shared memory. Keep your folder, quota, image, and optional PVC in a
private launch configuration. Do not copy credentials or another run's ENV.
The synthetic dataset requires no corpus downloads.

## Complete validation

From this directory on a four-GPU node:

```bash
./00_setup/verify.sh validation-run
```

The runner checks every GPU, executes the environment notebook, validates
schedule dependencies, renders both schedules and the bubble sweep, runs the
single-GPU baseline, then DDP/FSDP and both TP variants on two and four GPUs.
Both pipeline schedules use exactly two stages. Each command has a finite
timeout, a separate log, and a recorded exit code in `status.tsv`. The runner
fails if any check fails and refuses to overwrite an existing status file.
`tests/check_tp.py` compares manual TP logits, every parameter gradient, and
one optimizer step against the unsharded model. Modules without entry points
are exercised by these programs.

The default configuration runs 50 training steps. `train.batch_size` means
**per-rank batch** for DDP/FSDP and **global batch** for baseline/TP/PP. Record
this difference when comparing throughput; larger global batches change the
amount of work per optimizer step. Timing includes the first training step
and runtime initialization, so use longer runs for performance conclusions.

This seminar was copied from `origin/26s-mipt` at commit
`2dfae449664ef1dd4c6959f6e6f7117f39402d1e` into `26f_mipt`.

See [VALIDATION.md](VALIDATION.md) for validation results and the tested MI100 environment.
