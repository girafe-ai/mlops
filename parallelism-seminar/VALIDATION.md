# MI100 validation — 2026-11-11

The complete seminar passed on one Training node with **four AMD Instinct
MI100 GPUs** (32 GiB each, `gfx908`, XGMI links), Python 3.10.12, PyTorch
2.7.1+rocm6.3, HIP 6.3.42131, and the NCCL backend implemented by RCCL.
The allocation had 56 CPUs, 480000 MiB requested host RAM, 8192 MiB shared
memory, and 20480 MiB ephemeral storage. No existing PVC or external dataset
was used.

Source: `origin/26s-mipt` at `2dfae449664ef1dd4c6959f6e6f7117f39402d1e`.
Destination: `26f_mipt`. Changes are uncommitted.

## Coverage and evidence

**20/20 checks passed**, with the notebook retried after installing a missing
environment dependency. All training runs used the default configuration:
27.4M parameters, FP32, sequence length 256, batch size 16, 50 optimizer steps,
and four pipeline microbatches. The batch size is per-rank for DDP/FSDP and
global for baseline/TP/PP.

- Single-GPU baseline.
- DDP, FSDP, manual TP, and DTensor TP on two and four MI100 GPUs.
- Manual TP parity on two and four GPUs: logits, every parameter gradient,
  and one SGD update compared with the unsharded model.
- Two-stage AFAB and 1F1B pipeline training.
- Environment check, executed notebook, both schedule plots, and bubble sweep.
- AFAB/1F1B simulator tests across 30 configurations: dependencies, unique
  operations, device exclusivity, and the balanced-stage makespan.
- The `02_data_parallel/run.sh` wrapper, which additionally ran DDP/FSDP on
  two and four GPUs. These four repeated runs are recorded separately.

[Results directory](results/mi100-2026-11-11/) contains:

- [Final exit codes](results/mi100-2026-11-11/status.final.tsv) and
  [summary](results/mi100-2026-11-11/summary.json).
- [Main training metrics](results/mi100-2026-11-11/metrics.csv) and
  [wrapper metrics](results/mi100-2026-11-11/wrapper_metrics.csv).
- [Hardware, dependency versions, and Python source hashes](results/mi100-2026-11-11/hardware.json).
- Raw logs as text files under `logs/`, the executed notebook, default config,
  and the three generated plots under `plots/`.
- `manifest.json` with SHA-256 checksums and byte counts for the copied files.

All copied file checksums were verified locally. Every executed Python source
hash matched the current local source. All 11 main metric rows have finite
loss, positive throughput, positive elapsed time, and positive peak memory.
The pod was stopped after the results were copied and verified.

## Measured results

| Strategy      | GPUs | Tokens/s | Peak memory on rank 0, GiB | Final loss |
| ------------- | ---: | -------: | -------------------------: | ---------: |
| Baseline      |    1 |   70,576 |                      1.829 |      9.057 |
| DDP           |    2 |  130,540 |                      1.929 |      9.039 |
| FSDP          |    2 |  104,141 |                      1.713 |      9.039 |
| Manual TP     |    2 |   59,506 |                      1.568 |      9.058 |
| DTensor TP    |    2 |   50,586 |                      1.570 |      9.058 |
| DDP           |    4 |  259,305 |                      1.929 |      9.036 |
| FSDP          |    4 |  202,337 |                      1.639 |      9.036 |
| Manual TP     |    4 |   62,817 |                      1.438 |      9.058 |
| DTensor TP    |    4 |   51,021 |                      1.437 |      9.058 |
| AFAB pipeline |    2 |   52,842 |                      0.717 |      9.058 |
| 1F1B pipeline |    2 |   53,811 |                      0.537 |      9.058 |

These are short functional runs, not stable performance benchmarks. The timed
training region includes the first training step but excludes process startup.
DDP/FSDP process a larger global batch when the GPU count increases. TP/PP keep
one global batch. Synthetic random tokens verify execution and gradients;
the loss is not a measure of useful language-model quality.

## Environment repair and local checks

The base image had Jupyter Core but no `jupyter-nbconvert` command. The first
notebook check failed for that reason; installing `nbconvert==7.17.2` and
rerunning the unchanged notebook succeeded. The original status file and
failed log are preserved alongside the final status and successful retry.
Install `requirements.txt` before using `00_setup/verify.sh` on a fresh image.

Local Python 3.10 syntax checks, shell syntax checks, Ruff checks, Ruff
formatting, and Prettier passed. Local manual TP checks also passed on two
and four CPU Gloo processes. The local nodeenv installer failed while parsing
an upstream Node prerelease version, so the same hooks were run with a
temporary configuration selecting the already installed Node.js 24.
