from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pandas as pd
from groq import APIConnectionError, APIStatusError, Groq, RateLimitError
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["analysis", "hot_take", "reaction"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}


PROMPT = """You are classifying r/nba comments by discourse quality.

Return exactly one label name and nothing else.

Labels:
analysis - The comment makes a structured basketball argument using evidence, causal reasoning, stats, tactical detail, or concrete comparison.
hot_take - The comment makes a bold or confident basketball opinion with little supporting evidence.
reaction - The comment is mainly an immediate emotional response, joke, meme, agreement, disagreement, or low-context remark.

Comment:
{text}
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Groq zero-shot baseline on TakeMeter test split.")
    parser.add_argument("--data", default=str(ROOT / "data" / "takemeter_rnba_labeled.csv"))
    parser.add_argument("--output", default=str(ROOT / "reports" / "baseline_results.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="Optional test-row limit for smoke tests.")
    return parser.parse_args()


def test_split(csv_path: str, seed: int) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    frame = frame[["text", "label"]].dropna()
    frame["label_id"] = frame["label"].map(LABEL_TO_ID)
    _, temp_df = train_test_split(frame, test_size=0.30, stratify=frame["label_id"], random_state=seed)
    _, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label_id"], random_state=seed)
    return test_df.reset_index(drop=True)


def classify(client: Groq, text: str, max_attempts: int = 4) -> str:
    for attempt in range(max_attempts):
        try:
            response = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": PROMPT.format(text=text)}],
                temperature=0,
                max_tokens=8,
            )
            raw = (response.choices[0].message.content or "").strip().lower()
            normalized = raw.replace("`", "").replace(".", "").strip()
            return normalized if normalized in LABELS else "unparseable"
        except (APIConnectionError, APIStatusError, RateLimitError):
            if attempt == max_attempts - 1:
                raise
            time.sleep(2**attempt)
    return "unparseable"


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("Set GROQ_API_KEY before running the Groq baseline.")

    client = Groq(api_key=api_key)
    test_df = test_split(args.data, args.seed)
    if args.limit:
        test_df = test_df.head(args.limit)

    predictions = []
    for row_number, (_, row) in enumerate(test_df.iterrows(), start=1):
        predictions.append(classify(client, row["text"]))
        print(f"Classified {row_number}/{len(test_df)}")
        time.sleep(0.8)

    parseable = [prediction in LABELS for prediction in predictions]
    filtered = test_df[parseable].copy()
    filtered_predictions = [prediction for prediction, ok in zip(predictions, parseable) if ok]
    y_true = [LABEL_TO_ID[label] for label in filtered["label"]]
    y_pred = [LABEL_TO_ID[label] for label in filtered_predictions]

    results = {
        "model": "llama-3.3-70b-versatile",
        "prompt": PROMPT,
        "test_rows": len(test_df),
        "parseable_rows": len(filtered),
        "unparseable_rows": len(test_df) - len(filtered),
        "accuracy": accuracy_score(y_true, y_pred) if y_true else 0,
        "classification_report": classification_report(y_true, y_pred, target_names=LABELS, output_dict=True, zero_division=0)
        if y_true
        else {},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist() if y_true else [],
        "predictions": [
            {"text": row["text"], "true_label": row["label"], "predicted_label": prediction}
            for (_, row), prediction in zip(test_df.iterrows(), predictions)
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"accuracy": results["accuracy"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()

