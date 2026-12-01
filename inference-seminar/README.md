# Inference Formats Seminar

Export the course’s TinyUNet from PyTorch to ONNX, check that both runtimes
produce the same logits, and compare inference latency. Then register a custom
ONNX operator and load an XGBoost model into NVIDIA nvForest, the successor to
RAPIDS Forest Inference Library (FIL).

## Seminar notebook

Use [inference_formats.ipynb](inference_formats.ipynb) for the full seminar.
It includes demonstrations of ONNX export, an interactive Netron graph,
segmentation, provider benchmarks, a custom operator, and forest inference.
The [theory notes](SUMMARY.md) explain the model formats, runtime behavior,
and measurements used in those demonstrations.
The [model optimization lecture](../lectures/mlops_lect09_model_optimization.pdf)
covers ONNX, TensorRT, and reduced precision.
The [artifact directory](artifacts/) records how the bundled starting weights
were trained.

```bash
uv venv --python 3.12 inference-seminar/.venv
source inference-seminar/.venv/bin/activate
uv pip install -r inference-seminar/requirements.txt 'jupyterlab>=4.2,<5' netron
cd inference-seminar
jupyter lab inference_formats.ipynb
```

The default notebook runs on CPU. An NVIDIA setup uses
`requirements-cuda.txt` in place of `requirements.txt`. Set `USE_GPU = True`
in the notebook to add the configured CUDA and TensorRT providers. Verify
the NVIDIA dependencies in [the GPU setup](#run-live-comparisons-on-nvidia-gpus).
For a remote kernel, forward port 8080 to local port 8080 so the Netron cell
can display its graph.

To include nvForest on Linux, create its Python 3.11 environment from the
repository root. The notebook uses this environment automatically when it
finds it. XGBoost also runs in the standard CPU environment.

```bash
uv venv --python 3.11 inference-seminar/.forest-venv
uv pip install --python inference-seminar/.forest-venv/bin/python \
  -r inference-seminar/requirements-forest-cuda.txt
```

You can also open the bundled model directly from the repository root.

```bash
uvx --from netron netron --host 127.0.0.1 --browse inference-seminar/artifacts/shapes-tinyunet.onnx
```

## Run on CPU

Python 3.10–3.12 is suitable for scripts 01–04. Run commands from the repository
root. The scripts import TinyUNet from the course checkout and use seeded
synthetic inputs by default. On macOS, install Homebrew's `libomp` if XGBoost
reports a missing OpenMP runtime.

```bash
uv venv --python 3.12 inference-seminar/.venv
source inference-seminar/.venv/bin/activate
uv pip install -r inference-seminar/requirements.txt

python inference-seminar/01_export_onnx.py model.device=cpu
python inference-seminar/02_benchmark_backends.py model.device=cpu 'benchmark.providers=[cpu]'
python inference-seminar/03_custom_op_demo.py
python inference-seminar/04_fil_benchmark.py
```

The export writes a self-contained ONNX model and checks the graph and logits
with ONNX Runtime CPU. Its input is float32 RGB in NCHW order, with a dynamic
batch dimension and fixed spatial dimensions (256 × 512 by default). The
output contains three per-pixel class logits. The default export uses
reproducibly initialized weights, so use it to study graph structure and
numerical parity.

Script 04 trains on generated tabular data and saves the XGBoost model as
UBJSON. Environments with nvForest can also benchmark the same forest in
nvForest and verify the class probabilities against XGBoost. On macOS,
install the OpenMP runtime for XGBoost with `brew install libomp`.
Each script writes its outputs under `inference-seminar/results/`.
Set `paths.artifacts_dir` to give separate runs their own outputs.

## Use a course checkpoint or real images

Set `paths.cityscapes_checkpoint` to a TinyUNet state dictionary or a current
Cityscapes Tools Lightning checkpoint. Set `model.num_classes` and
`model.base_channels` to the values used for training. Use the same checkpoint,
model settings and ONNX path for both commands.

```bash
python inference-seminar/01_export_onnx.py \
  paths.cityscapes_checkpoint=/path/to/best.ckpt \
  paths.artifacts_dir=/tmp/inference-checkpoint

python inference-seminar/02_benchmark_backends.py \
  paths.cityscapes_checkpoint=/path/to/best.ckpt \
  paths.artifacts_dir=/tmp/inference-checkpoint \
  paths.cityscapes_input_dir=/path/to/leftImg8bit/val \
  benchmark.input_mode=images 'benchmark.providers=[cpu]'
```

Image mode loads the first files in sorted order from the input directory,
resizes them with bilinear interpolation, and scales RGB values to `[0, 1]`.
Use `export.input_mode=images` if you also want to check export parity on real
images. The scripts use local files and synthetic inputs.

## Run live comparisons on NVIDIA GPUs

Use a separate CUDA 12 environment with [cuDNN 9 and a compatible
driver](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).
Choose a PyTorch build that matches the toolkit in the image. Install
`requirements-cuda.txt` in that environment. The CPU and GPU ONNX Runtime
wheels provide the same Python module, so choose one wheel per environment.
The GPU wheel also provides the CPU execution provider. For the optional
TensorRT provider, make [TensorRT
10.9](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)
visible to the dynamic linker.

```bash
python inference-seminar/02_benchmark_backends.py model.device=cuda \
  paths.cityscapes_checkpoint=inference-seminar/artifacts/shapes-tinyunet.pt \
  benchmark.onnx_path=inference-seminar/artifacts/shapes-tinyunet.onnx \
  'benchmark.providers=[cpu,cuda,tensorrt]' \
  'benchmark.required_providers=[cpu,cuda,tensorrt]' \
  benchmark.profile_providers=true
```

Select only `[cpu,cuda]` in both lists for a CUDA setup without TensorRT.
To regenerate the ONNX on GPU, run `01_export_onnx.py model.device=cuda` with
the same checkpoint and set `export.onnx_path` for the resulting file.
Provider profiling runs separately from timing and records which providers
executed nodes, including any fallback. The benchmark writes each unavailable
provider’s reason to CSV and fails when it was required. A parity failure
always fails the benchmark and is recorded in the CSV. To compare RTX
8000 and MI100, run the PyTorch GPU backend on each, use ORT CPU as a
portable reference, and run CUDA and TensorRT on the NVIDIA machine.

Latency starts with an input tensor in host memory and ends with a NumPy
output in host memory. The CSV includes setup time, first-call time, warmed
p50/p95 latency, throughput, logit error and pixel-class agreement. Compare
batch sizes with `benchmark.batch_size=1` and `benchmark.batch_size=4`.
TensorRT caches compiled engines in the selected results directory. Use fresh
directories if you want to compare first-time engine builds.

### Run the forest comparison on NVIDIA

Use Linux with Python 3.11 or 3.12 and a CUDA 12 driver supported by
[nvForest](https://docs.nvidia.com/nvforest/latest/getting_started/). In a
separate environment, install `requirements-forest-cuda.txt` and run:

```bash
python inference-seminar/04_fil_benchmark.py fil.device=cuda fil.require_nvforest=true
```

The script trains on CPU so both engines can use one saved model. CUDA
inference timings include the transfer from the host array and the transfer
back to host memory. On Linux with nvForest installed, `fil.device=cpu` can
also compare both engines.
The [validation record](VALIDATION.md) includes captured RTX 8000 results.
