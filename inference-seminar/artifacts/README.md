# Bundled segmentation model

`shapes-tinyunet.onnx` is the course TinyUNet fit on generated images of
circles and rectangles. Its classes are background, circle and rectangle.
Use it to inspect the graph and demonstrate inference with a meaningful
segmentation mask. It has no Cityscapes training data or weights.

The model accepts float32 RGB in `[0, 1]` with shape `[batch, 3, 256, 512]`
and returns three float32 logit planes per image. It was exported with
ONNX opset 17 and checked with batch sizes 1 and 2. The matching PyTorch
weight file is `shapes-tinyunet.pt`.

| File                   | SHA-256                                                            |
| ---------------------- | ------------------------------------------------------------------ |
| `shapes-tinyunet.onnx` | `11a0d0e673ca9380be1fade5af77dfc85d7b76bb7741748d79d6f130e3e03ab5` |
| `shapes-tinyunet.pt`   | `7b51945047b3d6c614df17c998d40a0516b9f4efc943099588be0925f1239f7c` |

To fit and export a new pair, run these commands from the repository root
in the seminar environment. Use `cpu` for both devices on a CPU-only setup.
The example writes to a separate directory so the bundled pair stays
available for comparison.

```bash
run_dir=$(mktemp -d)
python inference-seminar/00_make_demo_checkpoint.py --device cuda \
  --output "$run_dir/shapes-tinyunet.pt"
python inference-seminar/01_export_onnx.py model.device=cuda \
  "paths.cityscapes_checkpoint=$run_dir/shapes-tinyunet.pt" \
  "export.onnx_path=$run_dir/shapes-tinyunet.onnx"
```
