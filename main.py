#!/usr/bin/env python3
"""
Full ML/NLP pipeline for reply classification.

- Loads dataset from /mnt/data/reply_classification_dataset.csv
- Preprocesses text (basic cleaning, drop missing)
- Trains baseline TF-IDF + LogisticRegression
- Fine-tunes distilbert-base-uncased with Hugging Face Trainer
- Evaluates using accuracy and macro F1
- Saves models and prints comparison/recommendation
"""

import os
import re
import random
import argparse
from pathlib import Path
from typing import Tuple, Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
import joblib

# Transformer imports
import torch
from datasets import Dataset, DatasetDict, ClassLabel, load_metric
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    set_seed,
)

# -----------------------
# Config / Hyperparams
# -----------------------
SEED = 42
RANDOM_STATE = SEED
DATA_PATH = "/mnt/data/reply_classification_dataset.csv"
OUTPUT_DIR = "./outputs_reply_classifier"
TFIDF_MODEL_PATH = os.path.join(OUTPUT_DIR, "tfidf_logreg.joblib")
TRANSFORMER_DIR = os.path.join(OUTPUT_DIR, "distilbert_finetuned")
PRETRAINED_MODEL = "distilbert-base-uncased"
NUM_LABELS = 3  # positive / negative / neutral

# Transformer training hyperparameters (tune as needed)
TRANSFORMER_EPOCHS = 2
PER_DEVICE_TRAIN_BATCH_SIZE = 8
PER_DEVICE_EVAL_BATCH_SIZE = 16
LR = 2e-5

os.makedirs(OUTPUT_DIR, exist_ok=True)
set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


# -----------------------
# Utilities
# -----------------------
def basic_clean(text: str) -> str:
    """Basic text cleaning: lower, remove emails, urls, pii-ish tokens, excess whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # remove emails
    text = re.sub(r'\S+@\S+\.\S+', ' ', text)
    # remove urls
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    # remove phone numbers (simple)
    text = re.sub(r'\+?\d[\d\-\(\) ]{7,}\d', ' ', text)
    # remove non-alphanumeric (keep spaces)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    # collapse whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def load_and_preprocess(csv_path: str) -> Tuple[pd.DataFrame, LabelEncoder]:
    """Load CSV and preprocess. Expects columns: text (or reply) and label."""
    df = pd.read_csv(csv_path)
    # Try to detect which column has text and which column has label
    # Common possible column names: 'text','reply','message','body','label','target'
    text_cols = [c for c in df.columns if c.lower() in ("text", "reply", "message", "body", "email", "reply_text")]
    label_cols = [c for c in df.columns if c.lower() in ("label", "target", "class", "category")]
    if len(text_cols) == 0:
        # fallback: use the first column as text
        text_col = df.columns[0]
    else:
        text_col = text_cols[0]
    if len(label_cols) == 0:
        # fallback: use the last column as label
        label_col = df.columns[-1]
    else:
        label_col = label_cols[0]

    df = df[[text_col, label_col]].rename(columns={text_col: "text", label_col: "label"})
    # Drop rows with missing label or missing text after cleaning
    df["text"] = df["text"].astype(str).map(basic_clean)
    df["label"] = df["label"].astype(str).str.strip().str.lower()

    # Remove empty texts or empty labels
    df = df[df["text"].str.strip() != ""]
    df = df[df["label"].str.strip() != ""]
    df = df.reset_index(drop=True)

    # Optionally, filter labels to expected ones or map synonyms
    # Map few likely variants to canonical labels
    label_map = {
        "pos": "positive",
        "yes": "positive",
        "interested": "positive",
        "no": "negative",
        "not interested": "negative",
        "reject": "negative",
        "neutral": "neutral",
        "maybe": "neutral",
        "n/a": "neutral",
    }
    df["label"] = df["label"].map(lambda x: label_map.get(x, x))

    # Encode labels
    le = LabelEncoder()
    df["label_id"] = le.fit_transform(df["label"])
    # Print label mapping
    print("Label mapping:", dict(zip(le.classes_, le.transform(le.classes_))))
    return df, le


# -----------------------
# Baseline Model: TF-IDF + Logistic Regression
# -----------------------
def train_baseline(df: pd.DataFrame, le: LabelEncoder) -> Dict:
    X = df["text"].values
    y = df["label_id"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y if len(np.unique(y)) > 1 else None
    )

    # TF-IDF
    tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9)
    X_train_tfidf = tfidf.fit_transform(X_train)
    X_test_tfidf = tfidf.transform(X_test)

    # Logistic Regression baseline
    clf = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
    clf.fit(X_train_tfidf, y_train)

    y_pred = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    print("\nBaseline (TF-IDF + LogisticRegression) results:")
    print(f"Accuracy: {acc:.4f}, Macro F1: {f1_macro:.4f}")
    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    # Save model + vectorizer
    joblib.dump({"tfidf": tfidf, "clf": clf, "label_encoder": le}, TFIDF_MODEL_PATH)
    print(f"Baseline model saved to {TFIDF_MODEL_PATH}")

    return {
        "model_type": "tfidf_logreg",
        "accuracy": acc,
        "f1_macro": f1_macro,
        "details": {"y_test": y_test, "y_pred": y_pred},
    }


# -----------------------
# Transformer fine-tuning with Hugging Face
# -----------------------
def df_to_hf_datasets(df: pd.DataFrame, le: LabelEncoder) -> DatasetDict:
    """
    Convert pandas DataFrame to Hugging Face DatasetDict with train/validation/test splits.
    We'll create train/val/test splits using stratification.
    """
    X = df["text"].tolist()
    y = df["label_id"].tolist()
    tmp = pd.DataFrame({"text": X, "label": y})
    train_df, testval_df = train_test_split(tmp, test_size=0.2, random_state=RANDOM_STATE, stratify=tmp["label"])
    val_df, test_df = train_test_split(testval_df, test_size=0.5, random_state=RANDOM_STATE, stratify=testval_df["label"])

    hf_train = Dataset.from_pandas(train_df.reset_index(drop=True))
    hf_val = Dataset.from_pandas(val_df.reset_index(drop=True))
    hf_test = Dataset.from_pandas(test_df.reset_index(drop=True))

    return DatasetDict({"train": hf_train, "validation": hf_val, "test": hf_test})


def compute_metrics_fn(p):
    preds = p.predictions.argmax(-1)
    labels = p.label_ids
    acc = accuracy_score(labels, preds)
    f1_macro = f1_score(labels, preds, average="macro")
    return {"accuracy": acc, "f1_macro": f1_macro}


def train_transformer(hf_datasets: DatasetDict, le: LabelEncoder) -> Dict:
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(PRETRAINED_MODEL, num_labels=len(le.classes_))

    def tokenize_batch(batch):
        return tokenizer(batch["text"], truncation=True, padding=False)

    tokenized = hf_datasets.map(tokenize_batch, batched=True, remove_columns=["text"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=TRANSFORMER_DIR,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        learning_rate=LR,
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        num_train_epochs=TRANSFORMER_EPOCHS,
        weight_decay=0.01,
        seed=SEED,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),  # use fp16 if GPU available
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )

    # Train
    print("\nStarting transformer fine-tuning (this may take a while on CPU)...")
    trainer.train()

    # Evaluate on test
    metrics = trainer.evaluate(tokenized["test"])
    print("\nTransformer evaluation on test set:")
    print(metrics)

    # Save model and tokenizer
    trainer.save_model(TRANSFORMER_DIR)
    tokenizer.save_pretrained(TRANSFORMER_DIR)
    print(f"Transformer model and tokenizer saved to {TRANSFORMER_DIR}")

    return {
        "model_type": "distilbert",
        "accuracy": float(metrics.get("eval_accuracy", 0.0)),
        "f1_macro": float(metrics.get("eval_f1_macro", 0.0)),
        "raw_metrics": metrics,
    }


# -----------------------
# Main pipeline
# -----------------------
def main(csv_path: str):
    print("Loading and preprocessing data...")
    df, le = load_and_preprocess(csv_path)
    n = len(df)
    print(f"Dataset size after cleaning: {n} examples")
    if n < 10:
        print("Warning: dataset is very small - transformer fine-tuning may overfit or be unstable.")

    # Baseline
    baseline_res = train_baseline(df, le)

    # Transformer
    hf_datasets = df_to_hf_datasets(df, le)
    transformer_res = train_transformer(hf_datasets, le)

    # Compare
    print("\n--- Model comparison ---")
    print(f"Baseline:   Accuracy={baseline_res['accuracy']:.4f}, MacroF1={baseline_res['f1_macro']:.4f}")
    print(f"Transformer:Accuracy={transformer_res['accuracy']:.4f}, MacroF1={transformer_res['f1_macro']:.4f}")

    # Recommend model for production
    # Basic heuristic: pick transformer if it gives materially better F1 and dataset size is sufficient (>200 examples),
    # else pick baseline for speed/efficiency.
    recommend = None
    if transformer_res["f1_macro"] - baseline_res["f1_macro"] > 0.03 and len(df) >= 200:
        recommend = "transformer"
    else:
        recommend = "baseline"

    print("\nRecommendation for production:")
    if recommend == "transformer":
        print(
            "Use the fine-tuned DistilBERT model in production: it achieved better macro-F1. "
            "Pros: higher accuracy on language nuances, handles context. Cons: heavier, needs GPU for fast inference; "
            "can be optimized (quantization/ONNX) for lower latency."
        )
    else:
        print(
            "Use the TF-IDF + Logistic Regression baseline in production: it's lightweight, fast, "
            "and often nearly as effective for short email replies — especially if dataset small. "
            "Pros: low latency, easy to deploy. Cons: less robust to nuanced phrasing than transformer."
        )

    # Save comparison to a simple report file
    report = {
        "baseline": {"accuracy": baseline_res["accuracy"], "f1_macro": baseline_res["f1_macro"]},
        "transformer": {"accuracy": transformer_res["accuracy"], "f1_macro": transformer_res["f1_macro"]},
        "recommendation": recommend,
    }
    joblib.dump(report, os.path.join(OUTPUT_DIR, "comparison_report.joblib"))
    print(f"\nSaved comparison report to {os.path.join(OUTPUT_DIR, 'comparison_report.joblib')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train reply classification baseline + transformer")
    parser.add_argument("--data", type=str, default=DATA_PATH, help="Path to CSV dataset")
    args = parser.parse_args()
    main(args.data)

pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu