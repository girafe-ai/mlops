# Image-to-mask ensemble

`shapes_pipeline` accepts one encoded PNG or JPEG per request as a `UINT8`
vector named `IMAGE_BYTES`. Follow the [server startup instructions](../README.md)
to install the TensorRT plan before starting the ensemble.

| Stage                      | Backend  | Contract                                                         |
| -------------------------- | -------- | ---------------------------------------------------------------- |
| `image_preprocess`         | Python   | Decode RGB, resize to 256 × 512, scale to `[0, 1]` and emit NCHW |
| `shapes_model`             | TensorRT | Run the same TinyUNet plan and emit three logit planes           |
| `segmentation_postprocess` | Python   | Convert the logits into masks and summary statistics             |

The public outputs are `PRED_MASK` with shape `[1, 256, 512]`, `COLOR_MASK`
with shape `[1, 256, 512, 3]`, a three-element `CLASS_HISTOGRAM` and one
`MEAN_CONFIDENCE` value. Masks use the model's resized image grid.

From `triton-seminar/`, send an image and print the model-level metrics.

```bash
python scripts/tests/test_pipeline.py image=/path/to/image.png print_metrics=true
curl -fsS http://localhost:8102/metrics | grep -E 'shapes_pipeline|shapes_model|image_preprocess|segmentation_postprocess'
```

Compare before/after counters for each stage over a series of requests.
Use the ensemble's request latency for the public endpoint and the individual
stage metrics to locate the cost of preprocessing, inference and postprocessing.
