# Inference formats and runtimes

TinyUNet segmentation and an XGBoost tree ensemble provide two examples of
running the same trained model on different runtimes. The demonstrations
connect model portability, numerical correctness, and inference performance.
[Seminar notebook](inference_formats.ipynb)

## From checkpoint to inference artifact

A **format** describes how the model is represented on disk. A **runtime**
loads that representation and executes it on available hardware. The seminar
uses these artifacts.

| Artifact                    | What it carries                                                                                       | How it is used                                                                        |
| --------------------------- | ----------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| TinyUNet PyTorch checkpoint | A state dictionary of learned parameters                                                              | The course's TinyUNet Python class reconstructs the network and loads the parameters. |
| TinyUNet ONNX model         | A computation graph, tensor types and shapes, operator attributes, and weights stored as initializers | ONNX Runtime loads the graph and executes it with one or more execution providers.    |
| XGBoost UBJSON model        | Tree structure, split thresholds, leaf values, and model metadata                                     | XGBoost and nvForest load the saved ensemble for inference.                           |

The ONNX **IR version** describes the structure of the model file. An
**opset** selects the operator definitions for a domain. The TinyUNet export
uses ONNX opset 17. Runtime compatibility depends on the IR, the operators
and tensor types used by the graph, and the capabilities of the target
execution provider. [ONNX IR specification](https://onnx.ai/onnx/repo-docs/IR.html) · [XGBoost model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html)

## TinyUNet and its tensor contract

The demo checkpoint was trained on generated images of circles and rectangles.
The exported graph expects float32 RGB values in `[0, 1]` in NCHW order.
The default input is `[N, 3, 256, 512]`. The height and width are fixed for
this trace, and the symbolic dimension `N` allows different batch sizes.
The output has shape `[N, 3, 256, 512]`. Its three channels are logits
for background, circle, and rectangle. Applying `argmax(axis=1)` produces
one class ID per pixel and a mask of shape `[N, 256, 512]`.

In Netron, `MaxPool` reduces the spatial resolution in the encoder,
`ConvTranspose` restores it in the decoder, and `Concat` joins decoder
features with encoder features through skip connections. The graph's input
metadata explains why changing the batch size works and cropping the image
by one pixel triggers a runtime shape error. [PyTorch ONNX export](https://docs.pytorch.org/docs/stable/onnx.html) · [Netron](https://github.com/lutzroeder/netron)

## Correctness before speed

The seminar checks three distinct properties.

| Check                               | What the result establishes                                                                                                                                                       |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `onnx.checker.check_model`          | The exported file has a valid ONNX structure.                                                                                                                                     |
| Logit parity for batches of 1 and 2 | ONNX Runtime and PyTorch agree within the numerical tolerance on the tested inputs.                                                                                               |
| Pixel agreement                     | The argmax masks agree at a given fraction of pixels. The demo reports agreement with the synthetic labels, and the backend benchmark reports agreement with PyTorch predictions. |

The parity check accepts absolute error up to
`atol + rtol × abs(reference)` for each element. The export defaults are
`atol = 1e-4` and `rtol = 1e-3`. The maximum absolute error is a useful
summary alongside the tolerance check. Two nearly tied logits can swap order
after a small floating-point change, so mask agreement adds information to
the logit comparison. [Validation results](VALIDATION.md#export-and-segmentation)

## ONNX Runtime execution providers

An **execution provider** supplies implementations for operations or
subgraphs on a particular backend. The benchmark uses CPU, CUDA, and
TensorRT sessions. The TensorRT session sets the provider order to TensorRT,
CUDA, then CPU. ONNX Runtime partitions the graph according to provider
support and priority, so a graph can execute across multiple providers.

The profile reports which provider ran the work. In the recorded TinyUNet
run, the CUDA profile had 27 execution events and the TensorRT profile had
one fused engine event. An engine can execute a subgraph with many ONNX
nodes. The unit being counted is a profiled execution event. [ONNX Runtime execution providers](https://onnxruntime.ai/docs/execution-providers/) · [TensorRT execution provider](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html)

## Reading latency and throughput

The benchmark starts with inputs in host memory and stops when outputs
are ready in host memory. The GPU numbers include transfers in both
directions. This matches a caller that supplies and consumes CPU arrays.
A GPU-resident pipeline has a different measurement boundary. ONNX Runtime
I/O binding can keep inputs and outputs on the device. [ONNX Runtime I/O binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html)

- **Session setup and first-call latency** capture startup costs. The table
  times them separately. TensorRT may build an engine on the first call, and
  an engine cache can avoid that build on a later compatible run.
- **Warmed p50 and p95** describe median and tail latency per batch after
  warm-up. The seminar uses three warm-up calls and 20 timed calls for each
  case, so the reported p95 describes this sample.
- **Throughput** is the number of items in a batch divided by average batch
  latency in seconds. Larger batches can improve throughput while increasing
  latency per request. The speedup column divides CPU p50 by GPU p50 for
  the same batch size and runtime family.

In the recorded batch-1 TinyUNet run, ONNX Runtime CPU had a warmed p50 of
33.10 ms and TensorRT had a warmed p50 of 1.60 ms. The first TensorRT call
with an empty engine cache took 4.67 s. These measurements answer different
deployment questions for a long-lived service and a process that handles
only a few calls. [Recorded benchmark](VALIDATION.md#export-and-segmentation)

## Custom operators and runtime dependencies

The custom graph contains `ai.onnx.contrib::AddOne`. The file records a
domain, operator name, tensor contract, and graph edges. The demonstration
registers ONNX Runtime Extensions and enables the Python implementation
before creating the session. The same file fails to load in a session
without that registration because the runtime cannot resolve the operator.

Here the computation can also be expressed as standard ONNX `Add` with a
scalar initializer. This example connects the choice of operators to the
runtime libraries required by a deployment. [ONNX Runtime Extensions](https://onnxruntime.ai/docs/extensions/) · [ONNX Add](https://onnx.ai/onnx/operators/onnx__Add.html)

## Tree inference with XGBoost and nvForest

Each row follows feature splits to one leaf in each tree. The ensemble
aggregates leaf scores, and the multiclass objective turns those scores into
class probabilities. XGBoost trains the demo model and saves it as UBJSON.
Both XGBoost and nvForest then perform inference on that saved model, and
the benchmark checks probability parity before comparing performance.

**RAPIDS FIL** was cuML's inference engine for fitted tree ensembles.
Its `ForestInference` API loaded models from libraries such as XGBoost and
LightGBM for prediction. **nvForest** is NVIDIA's standalone successor.
It supplies CPU and GPU tree inference, which lets the demo compare
implementations without retraining the model for each engine.
[RAPIDS FIL API](https://docs.nvidia.com/cuml/26.08/api/generated/cuml.fil.ForestInference/) · [Migration to nvForest](https://docs.nvidia.com/nvforest/latest/fil_migration/)

Both engines used a four-thread OpenMP budget. For one row, both had lower
p50 on CPU. The first measured batch size with lower GPU p50 was 64 rows
for nvForest and 2,048 rows for XGBoost. At 256 and 512 rows, XGBoost CPU
still had lower latency than XGBoost CUDA, while nvForest CUDA had the
lowest p50 among the four measured configurations. Small batches provide
little parallel work per call. The overhead of a call and the size of the
workload help explain why the crossover depends on the engine.
[Recorded forest benchmark](VALIDATION.md#forest-inference)

## Discussion with students

| Deployment question                                           | Evidence from the seminar                                                                                                                                             |
| ------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Which artifacts and libraries must ship for inference?        | The checkpoint and ONNX graph package the model differently, and the custom operator demonstrates an additional runtime dependency.                                   |
| How do we know that switching runtimes preserves predictions? | Structural validation, sampled logit parity, and class agreement check different properties.                                                                          |
| Which device and runtime fit the workload?                    | Batch size, p95, throughput, first-call latency, and the cost of moving data affect the choice. The neural network and tree ensemble show different scaling behavior. |
