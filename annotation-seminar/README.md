# Data annotation seminar

A 90-minute, instructor-led demonstration. Present the labeling yourself while the audience follows the UI and the exported datasets.

- [Presenter script](SEMINAR.md) has the timeline, screen-by-screen steps, examples, and fallbacks.
- [Setup and rehearsal](instructions/README.md) links to the individual guides for CVAT, Label Studio, Doccano, and Argilla.
- [YOLOv7 preview](examples/yolov7-preview.jpg), [COCO predictions](examples/instances_default.json), and [Label Studio tasks with predictions](label_studio/reviews_with_predictions.json) come from real CPU model runs. They can be used during the demo without running inference again.

## Materials

| Path                             | Use                                                                                                 |
| -------------------------------- | --------------------------------------------------------------------------------------------------- |
| `assets/images/`                 | Six CVAT frames, including two dogs in one frame, a negative frame, and one intentionally small dog |
| `assets/texts/reviews.csv`       | 50 reviews from the earlier course branch                                                           |
| `label_studio/`                  | Sentiment and pairwise configurations, task files, and Compose services                             |
| `assets/texts/support_ner.jsonl` | Three synthetic support tickets for Doccano                                                         |
| `scripts/seed_argilla.py`        | Creates the Argilla dataset from the same response pairs used in Label Studio                       |

## Source material and models

The three original dog photographs and `reviews.csv` are copied from the spring 2026 seminar. The paired and tiny images are derived from those photographs. The negative image, NER tickets, and response candidates were created for this demo. [Spring seminar commit](https://github.com/girafe-ai/mlops/commit/2dfae449664ef1dd4c6959f6e6f7117f39402d1e)

YOLOv7 uses the official release weights with built-in NMS. The sentiment model is Cardiff NLP's English Twitter RoBERTa, licensed CC BY 4.0, using Xenova's pinned quantized ONNX conversion. The weights are cached locally under `models/` and excluded from Git. [YOLOv7 release](https://github.com/WongKinYiu/yolov7/releases/tag/v0.1) · [Cardiff NLP model card](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) · [ONNX conversion](https://huggingface.co/Xenova/twitter-roberta-base-sentiment-latest/tree/f3ec4d0925f90c3ca7ee7814f52d6ee7cf180445)
