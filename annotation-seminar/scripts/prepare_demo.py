# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy>=1.26,<3", "onnxruntime>=1.20,<2", "Pillow>=10,<14", "tokenizers>=0.21,<1"]
# ///
"""Run the two CPU models and prepare the seminar's importable fixtures."""

import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageOps
from sentiment import SentimentModel

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "assets/images"
MODELS = ROOT / "models"
THRESHOLD = 0.25
DOG_CLASS = 16  # Zero-based COCO model class index, per the CVAT function.
SIZE = 640


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def cpu_session(path):
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run scripts/download_models.sh first.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def read_image(path):
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def prepare_extra_images():
    canvas = Image.new("RGB", (640, 384), (220, 219, 216))
    for slot, name in enumerate(("dog1.jpg", "dog2.jpg")):
        tile = ImageOps.contain(read_image(IMAGES / name), (288, 336))
        origin = (16 + slot * 320 + (288 - tile.width) // 2, (384 - tile.height) // 2)
        canvas.paste(tile, origin)
    canvas.save(IMAGES / "dog4-pair.jpg", quality=92)

    # A synthetic negative keeps the true object count independent of the detector.
    canvas = Image.new("RGB", (640, 384), (221, 224, 232))
    drawing = ImageDraw.Draw(canvas)
    drawing.rectangle((80, 100, 265, 280), fill=(110, 124, 145))
    drawing.ellipse((373, 135, 537, 299), fill=(211, 170, 92))
    canvas.save(IMAGES / "dog5-empty.jpg", quality=92)

    # Reuse the source photograph at a size that makes detection harder.
    tile = ImageOps.contain(read_image(IMAGES / "dog1.jpg"), (32, 32))
    canvas = Image.new("RGB", (640, 384), "#ededed")
    canvas.paste(tile, (320, 192))
    canvas.save(IMAGES / "dog6-tiny.jpg", quality=92)


def detect_dogs(session, image):
    width, height = image.size
    ratio = min(SIZE / width, SIZE / height)
    scaled = image.resize(
        (round(width * ratio), round(height * ratio)), Image.Resampling.BILINEAR
    )
    offset_x = (SIZE - scaled.width) / 2
    offset_y = (SIZE - scaled.height) / 2
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    canvas.paste(scaled, (round(offset_x - 0.1), round(offset_y - 0.1)))
    tensor = np.ascontiguousarray(
        np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
    )
    rows = session.run(None, {session.get_inputs()[0].name: tensor})[0]
    for _, x1, y1, x2, y2, label, score in rows:
        if int(label) != DOG_CLASS or score < THRESHOLD:
            continue
        left = int(np.clip(round((x1 - offset_x) / ratio), 0, width))
        top = int(np.clip(round((y1 - offset_y) / ratio), 0, height))
        right = int(np.clip(round((x2 - offset_x) / ratio), 0, width))
        bottom = int(np.clip(round((y2 - offset_y) / ratio), 0, height))
        if right > left and bottom > top:
            yield left, top, right, bottom, float(score)


def prepare_cvat(session):
    prepare_extra_images()
    categories = [{"id": 1, "name": "dog", "supercategory": "animal"}]
    images = []
    annotations = []
    sheet = Image.new("RGB", (960, 480), "#efefef")
    sheet_label = ImageDraw.Draw(sheet)

    for image_id, path in enumerate(sorted(IMAGES.glob("dog*.jpg")), 1):
        image = read_image(path)
        images.append(
            {
                "id": image_id,
                "file_name": path.name,
                "width": image.width,
                "height": image.height,
            }
        )
        started = perf_counter()
        dogs = list(detect_dogs(session, image))
        print(
            f"{path.name}: {len(dogs)} detection(s), {perf_counter() - started:.2f} s"
        )
        overlay = ImageDraw.Draw(image)
        for x1, y1, x2, y2, score in dogs:
            width, height = x2 - x1, y2 - y1
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x1, y1, width, height],
                    "area": width * height,
                    "iscrowd": 0,
                    "score": round(score, 4),
                }
            )
            overlay.rectangle(
                (x1, y1, x2, y2), outline="#fa4c1c", width=max(3, image.width // 80)
            )

        thumbnail = ImageOps.contain(image, (304, 206))
        column, row = (image_id - 1) % 3, (image_id - 1) // 3
        x, y = column * 320, row * 240
        sheet.paste(thumbnail, (x + (320 - thumbnail.width) // 2, y + 8))
        sheet_label.text(
            (x + 12, y + 219), f"{path.name} | {len(dogs)} dog(s)", fill="black"
        )

    write_json(
        ROOT / "examples/instances_default.json",
        {
            "info": {
                "description": "YOLOv7 CPU predictions at score >= 0.25, before human review"
            },
            "licenses": [],
            "categories": categories,
            "images": images,
            "annotations": annotations,
        },
    )
    sheet.save(ROOT / "examples/yolov7-preview.jpg", quality=88)


def prepare_label_studio(model):
    tasks = []
    with (ROOT / "assets/texts/reviews.csv").open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            tasks.append({"data": {"review_id": int(row["id"]), "text": row["text"]}})

    write_json(ROOT / "label_studio/reviews.json", tasks)
    for task in tasks:
        task["predictions"] = [model.predict(task["data"]["text"])]
    write_json(ROOT / "label_studio/reviews_with_predictions.json", tasks)
    print(f"{len(tasks)} text predictions")


def main():
    yolo = cpu_session(MODELS / "yolov7-nms-640.onnx")
    sentiment = SentimentModel(MODELS / "sentiment")
    prepare_cvat(yolo)
    prepare_label_studio(sentiment)


if __name__ == "__main__":
    main()
