# /// script
# requires-python = ">=3.10"
# dependencies = ["Flask>=3.1,<4", "numpy>=1.26,<3", "onnxruntime>=1.20,<2", "tokenizers>=0.21,<1"]
# ///
"""Serve the Label Studio inference protocol for the seminar sentiment project."""

import os
from pathlib import Path

from flask import Flask, abort, request
from sentiment import MODEL_VERSION, SentimentModel

default_models = Path(__file__).resolve().parents[1] / "models/sentiment"
model = SentimentModel(Path(os.environ.get("SENTIMENT_MODEL_DIR", default_models)))
app = Flask(__name__)


@app.get("/")
@app.get("/health")
def health():
    return {"status": "UP", "model_class": "SentimentModel"}


@app.post("/setup")
def setup():
    return {"model_version": MODEL_VERSION}


@app.post("/predict")
def predict():
    payload = request.get_json()
    tasks = payload.get("tasks") if isinstance(payload, dict) else None
    if not isinstance(tasks, list):
        abort(400, "Expected a list of tasks.")
    try:
        texts = [task["data"]["text"] for task in tasks]
    except (KeyError, TypeError):
        abort(400, "Each task requires data.text.")
    if not all(isinstance(text, str) for text in texts):
        abort(400, "Each data.text must be a string.")
    return {"results": [model.predict(text) for text in texts]}


if __name__ == "__main__":
    app.run(host=os.environ.get("ML_BACKEND_BIND", "127.0.0.1"), port=9090)
