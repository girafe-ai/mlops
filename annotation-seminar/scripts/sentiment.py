"""Shared RoBERTa inference for the live backend and the offline demo."""

import json

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_VERSION = "twitter-roberta-base-sentiment-latest-onnx-int8-f3ec4d0"


class SentimentModel:
    def __init__(self, model_dir):
        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.labels = config["id2label"]
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "model_quantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_names = {value.name for value in self.session.get_inputs()}

    def predict(self, text):
        encoded = self.tokenizer.encode(text)
        values = {
            "input_ids": encoded.ids,
            "attention_mask": encoded.attention_mask,
            "token_type_ids": encoded.type_ids,
        }
        inputs = {
            name: np.array([values[name]], dtype=np.int64) for name in self.input_names
        }
        logits = self.session.run(None, inputs)[0][0]
        probabilities = np.exp(logits - np.max(logits))
        probabilities /= probabilities.sum()
        label_id = int(np.argmax(probabilities))
        return {
            "model_version": MODEL_VERSION,
            "score": round(float(probabilities[label_id]), 4),
            "result": [
                {
                    "from_name": "sentiment",
                    "to_name": "review",
                    "type": "choices",
                    "value": {"choices": [self.labels[str(label_id)].lower()]},
                }
            ],
        }
