# Inference seminar validation

On 2026-11-25, the four demonstration scripts ran locally on macOS with Python 3.12 and
again on a Quadro RTX 8000 in VK Training. The Linux segmentation environment
used Python 3.10, PyTorch 2.8.0+cu128, ONNX Runtime 1.22.0, TensorRT 10.9.0.34
and ONNX Runtime Extensions 0.15.2. The separate forest environment used Python
3.11, XGBoost 3.0.5, nvForest 26.6.0 and Treelite 4.6.1.

## Export and segmentation

- TinyUNet fit on generated shapes for 120 steps. On eight held-out scenes,
  IoU was 0.9985 for background, 0.9923 for circles and 0.9864 for rectangles.
- ONNX graph validation passed with 27 nodes. Export parity passed on batch
  sizes 1 and 2, with a maximum absolute logit error of `4.77e-6` against
  PyTorch on CUDA. The bundled files and their hashes are in [artifacts](artifacts/).
- ONNX Runtime completed strict provider checks at batch sizes 1 and 4. The
  profiles showed 27 CUDA events in the CUDA session and one fused TensorRT
  engine event in the TensorRT session. No CPU execution events appeared in
  either GPU profile. Maximum absolute error across both batches was
  `2.38e-6` for ORT CPU, `0` for ORT CUDA and `1.91e-6` for TensorRT
  against PyTorch on the corresponding device.
- The custom ONNX operator returned `[2.0, 3.5, 8.0]` for `[1.0, 2.5, 7.0]`
  and passed its numerical assertion.

The table records one host-to-host latency run at 256 × 512, with three
warm-up calls and 20 timed calls per measurement. CPU timings used four
threads. Cold TensorRT inference took about 4.67 s at batch size 1, including
engine construction.

| Backend      | Batch 1 p50 / p95 (ms) | Batch 4 p50 / p95 (ms) |
| ------------ | ---------------------: | ---------------------: |
| PyTorch CPU  |          44.47 / 45.61 |        190.61 / 197.72 |
| PyTorch CUDA |            2.63 / 2.64 |            9.76 / 9.78 |
| ORT CPU      |          33.10 / 34.22 |        122.55 / 126.53 |
| ORT CUDA     |            2.51 / 2.51 |            8.73 / 8.75 |
| ORT TensorRT |            1.60 / 1.62 |            5.86 / 5.89 |

The [run commands](README.md#run-live-comparisons-on-nvidia-gpus) include
provider profiling and required-provider settings. Separate result directories
give each batch size its own TensorRT engine cache.

The [seminar notebook](inference_formats.ipynb) ran end to end on macOS in
CPU mode and on the teaching pod in CPU and GPU modes. It served the exported
model through Netron, matched the generated segmentation labels on 99.98% of
pixels, and verified that the runtime rejects a different input height.
For the same generated scene, ORT CUDA and TensorRT both agreed with ORT CPU
within `7.63e-6` absolute logit error.
The notebook also verified that ONNX Runtime needs the extension to load
the custom operator.

## Forest inference

The notebook compared XGBoost and nvForest on CPU and RTX 8000 with
batch sizes of 1, 64, 256, 512, 1,024, and 2,048 rows. Both engines used
the same four-thread OpenMP budget. GPU latency includes copying inputs
to the device and outputs back to the host. Each case used 20 timed calls
after three warm-up calls. Maximum absolute probability error between
the engines was `3.28e-07`.

|  Rows | XGBoost CPU p50 / p95 (ms) | XGBoost CUDA p50 / p95 (ms) | nvForest CPU p50 / p95 (ms) | nvForest CUDA p50 / p95 (ms) |
| ----: | -------------------------: | --------------------------: | --------------------------: | ---------------------------: |
|     1 |                0.47 / 0.51 |                 4.16 / 4.19 |                 0.02 / 0.02 |                  0.18 / 0.19 |
|    64 |                1.11 / 1.23 |                 4.24 / 4.28 |                 0.66 / 0.70 |                  0.22 / 0.23 |
|   256 |                1.13 / 1.17 |                 4.20 / 4.25 |                 1.39 / 1.40 |                  0.22 / 0.22 |
|   512 |                1.71 / 1.74 |                 4.24 / 4.28 |                 2.81 / 2.81 |                  0.22 / 0.23 |
| 1,024 |                2.91 / 2.95 |                 4.27 / 4.28 |                 5.51 / 5.64 |                  0.23 / 0.24 |
| 2,048 |                5.42 / 5.45 |                 4.70 / 4.74 |               11.19 / 11.20 |                  0.27 / 0.28 |
