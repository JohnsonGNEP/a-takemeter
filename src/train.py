from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[1]
LABELS = ["analysis", "hot_take", "reaction"]
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
ID_TO_LABEL = {index: label for label, index in LABEL_TO_ID.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for TakeMeter.")
    parser.add_argument("--data", default=str(ROOT / "data" / "takemeter_rnba_labeled.csv"))
    parser.add_argument("--model", default="distilbert-base-uncased")
    parser.add_argument("--output-dir", default=str(ROOT / "models" / "takemeter-distilbert"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def split_data(csv_path: str, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    frame = pd.read_csv(csv_path)
    frame = frame[["text", "label"]].dropna()
    frame["label_id"] = frame["label"].map(LABEL_TO_ID)
    train_df, temp_df = train_test_split(
        frame,
        test_size=0.30,
        stratify=frame["label_id"],
        random_state=seed,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label_id"],
        random_state=seed,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    reports_dir = Path(args.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = split_data(args.data, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def tokenize(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(batch["text"], truncation=True, max_length=256)

    train_ds = Dataset.from_pandas(train_df.rename(columns={"label_id": "labels"})).map(tokenize, batched=True, remove_columns=["text", "label"])
    val_ds = Dataset.from_pandas(val_df.rename(columns={"label_id": "labels"})).map(tokenize, batched=True, remove_columns=["text", "label"])
    test_ds = Dataset.from_pandas(test_df.rename(columns={"label_id": "labels"})).map(tokenize, batched=True, remove_columns=["text", "label"])

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=len(LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        seed=args.seed,
        data_seed=args.seed,
        report_to=[],
    )

    def compute_metrics(eval_pred: tuple[np.ndarray, np.ndarray]) -> dict[str, float]:
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, predictions),
            "macro_f1": f1_score(labels, predictions, average="macro", zero_division=0),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    predictions = trainer.predict(test_ds)
    predicted_ids = np.argmax(predictions.predictions, axis=-1)
    true_ids = np.array(test_df["label_id"])
    probabilities = torch.softmax(torch.tensor(predictions.predictions), dim=-1).numpy()

    report = classification_report(true_ids, predicted_ids, target_names=LABELS, output_dict=True, zero_division=0)
    matrix = confusion_matrix(true_ids, predicted_ids, labels=list(range(len(LABELS))))

    wrong_examples = []
    for row_index, (true_id, pred_id) in enumerate(zip(true_ids, predicted_ids)):
        if true_id != pred_id:
            wrong_examples.append(
                {
                    "text": test_df.loc[row_index, "text"],
                    "true_label": ID_TO_LABEL[int(true_id)],
                    "predicted_label": ID_TO_LABEL[int(pred_id)],
                    "confidence": float(probabilities[row_index][pred_id]),
                }
            )

    sample_predictions = []
    for row_index in range(min(5, len(test_df))):
        pred_id = int(predicted_ids[row_index])
        sample_predictions.append(
            {
                "text": test_df.loc[row_index, "text"],
                "true_label": test_df.loc[row_index, "label"],
                "predicted_label": ID_TO_LABEL[pred_id],
                "confidence": float(probabilities[row_index][pred_id]),
            }
        )

    results = {
        "model": args.model,
        "labels": LABELS,
        "hyperparameters": {
            "epochs": args.epochs,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "selection_metric": "validation macro_f1",
        },
        "split_sizes": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "wrong_examples": wrong_examples[:10],
        "sample_predictions": sample_predictions,
    }
    (reports_dir / "evaluation_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(LABELS)), LABELS, rotation=35, ha="right")
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("TakeMeter Fine-Tuned Confusion Matrix")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            ax.text(col, row, matrix[row, col], ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=180)

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(json.dumps({"accuracy": report["accuracy"], "output_dir": str(output_dir)}, indent=2))


if __name__ == "__main__":
    main()




