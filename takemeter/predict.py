from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_DIR = ROOT / "models" / "takemeter-distilbert"


class TakeMeterClassifier:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        self.model_dir = Path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
        self.model.eval()

    @torch.inference_mode()
    def classify(self, text: str) -> dict[str, float | str]:
        encoded = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256)
        logits = self.model(**encoded).logits[0]
        probabilities = torch.softmax(logits, dim=-1)
        confidence, predicted_id = torch.max(probabilities, dim=0)
        label = self.model.config.id2label[int(predicted_id)]
        return {"label": label, "confidence": float(confidence)}

