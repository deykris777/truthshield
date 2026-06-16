"""
TruthShield — Multi-task training script.

Alternates batches between the *news* (real / fake) and *phishing*
(safe / phishing) tasks, using class-weighted cross-entropy, linear
warmup, and macro-F1 based checkpoint selection.
"""

import os
import sys
import math
from itertools import cycle

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import DistilBertTokenizerFast, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight

# ── project imports ─────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml.model import TruthShield, save_model


# ── constants ───────────────────────────────────────────────────────────────
MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 128
BATCH_SIZE = 16
EPOCHS = 3
LR = 2e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.10
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "truthshield.pt")
DATA_DIR = os.path.join(os.path.dirname(__file__), "datasets")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ═══════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════

class TextDataset(Dataset):
    """Simple dataset that stores pre-tokenized encodings + labels."""

    def __init__(self, encodings: dict, labels: list[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ═══════════════════════════════════════════════════════════════════════════
# Data helpers
# ═══════════════════════════════════════════════════════════════════════════

def load_and_split(csv_path: str):
    """Load a CSV and return stratified 70 / 15 / 15 splits."""
    df = pd.read_csv(csv_path)
    texts = df["text"].astype(str).tolist()
    labels = df["label"].astype(int).tolist()

    # 70 / 30  →  then 30 → 15 / 15  (i.e. 50/50 of the 30 %)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        texts, labels, test_size=0.30, stratify=labels, random_state=42,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42,
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def tokenize(texts: list[str], tokenizer: DistilBertTokenizerFast) -> dict:
    """Tokenize a list of strings with the shared tokenizer."""
    enc = tokenizer(
        texts,
        max_length=MAX_LEN,
        padding=True,
        truncation=True,
        return_tensors="pt",
    )
    return enc


def make_loader(encodings: dict, labels: list[int], shuffle: bool = True) -> DataLoader:
    """Wrap encodings + labels into a DataLoader."""
    ds = TextDataset(encodings, labels)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def class_weights(labels: list[int]) -> torch.Tensor:
    """Compute inverse-frequency class weights for CrossEntropyLoss."""
    classes = np.unique(labels)
    weights = compute_class_weight("balanced", classes=classes, y=np.array(labels))
    return torch.tensor(weights, dtype=torch.float32).to(DEVICE)


# ═══════════════════════════════════════════════════════════════════════════
# Evaluation
# ═══════════════════════════════════════════════════════════════════════════

@torch.no_grad()
def evaluate(
    model: TruthShield,
    loader: DataLoader,
    criterion: nn.CrossEntropyLoss,
    task: str,
) -> tuple[float, float]:
    """Return (avg_loss, macro_f1) on the given loader."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0

    for batch in loader:
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)
        labels = batch["labels"].to(DEVICE)

        logits = model(input_ids, attention_mask, task=task)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        preds = logits.argmax(dim=-1).cpu().tolist()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(loader), 1)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    model.train()
    return avg_loss, f1


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════

def train() -> None:
    print(f"Device: {DEVICE}\n")

    # ── tokenizer ───────────────────────────────────────────────────────
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    # ── load data ───────────────────────────────────────────────────────
    news_csv = os.path.join(DATA_DIR, "welface.csv")
    phish_csv = os.path.join(DATA_DIR, "phishing.csv")

    print("Loading news dataset ...")
    n_tr_x, n_tr_y, n_va_x, n_va_y, n_te_x, n_te_y = load_and_split(news_csv)
    print(f"  train={len(n_tr_x)}  val={len(n_va_x)}  test={len(n_te_x)}")

    print("Loading phishing dataset ...")
    p_tr_x, p_tr_y, p_va_x, p_va_y, p_te_x, p_te_y = load_and_split(phish_csv)
    print(f"  train={len(p_tr_x)}  val={len(p_va_x)}  test={len(p_te_x)}\n")

    # ── tokenize ────────────────────────────────────────────────────────
    print("Tokenizing ...")
    news_train_loader = make_loader(tokenize(n_tr_x, tokenizer), n_tr_y)
    news_val_loader = make_loader(tokenize(n_va_x, tokenizer), n_va_y, shuffle=False)
    news_test_loader = make_loader(tokenize(n_te_x, tokenizer), n_te_y, shuffle=False)

    phish_train_loader = make_loader(tokenize(p_tr_x, tokenizer), p_tr_y)
    phish_val_loader = make_loader(tokenize(p_va_x, tokenizer), p_va_y, shuffle=False)
    phish_test_loader = make_loader(tokenize(p_te_x, tokenizer), p_te_y, shuffle=False)
    print("Done.\n")

    # ── class-weighted losses ───────────────────────────────────────────
    news_criterion = nn.CrossEntropyLoss(weight=class_weights(n_tr_y))
    phish_criterion = nn.CrossEntropyLoss(weight=class_weights(p_tr_y))

    # ── model, optimizer, scheduler ─────────────────────────────────────
    model = TruthShield(model_name=MODEL_NAME, freeze_encoder=True).to(DEVICE)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Encoder FROZEN. Trainable: {trainable:,} / {total:,} params\n")

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY,
    )

    steps_per_epoch = len(news_train_loader) + len(phish_train_loader)
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = math.ceil(total_steps * WARMUP_RATIO)

    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(
        f"Steps/epoch={steps_per_epoch}  total={total_steps}  "
        f"warmup={warmup_steps}\n"
    )

    # ── training ────────────────────────────────────────────────────────
    best_avg_f1 = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_news_loss = 0.0
        running_phish_loss = 0.0
        news_steps = 0
        phish_steps = 0

        # Alternate one news batch, one phishing batch until both are exhausted
        news_iter = iter(news_train_loader)
        phish_iter = iter(phish_train_loader)

        # Cycle the shorter loader so both are consumed evenly
        max_batches = max(len(news_train_loader), len(phish_train_loader))
        news_cycle = cycle(news_train_loader)
        phish_cycle = cycle(phish_train_loader)

        for step_idx in range(max_batches):
            # ── news batch ──────────────────────────────────────────────
            try:
                n_batch = next(news_iter)
            except StopIteration:
                n_batch = next(news_cycle)

            n_ids = n_batch["input_ids"].to(DEVICE)
            n_mask = n_batch["attention_mask"].to(DEVICE)
            n_labels = n_batch["labels"].to(DEVICE)

            n_logits = model(n_ids, n_mask, task="news")
            n_loss = news_criterion(n_logits, n_labels)

            optimizer.zero_grad()
            n_loss.backward()
            optimizer.step()
            scheduler.step()
            running_news_loss += n_loss.item()
            news_steps += 1

            # ── phishing batch ──────────────────────────────────────────
            try:
                p_batch = next(phish_iter)
            except StopIteration:
                p_batch = next(phish_cycle)

            p_ids = p_batch["input_ids"].to(DEVICE)
            p_mask = p_batch["attention_mask"].to(DEVICE)
            p_labels = p_batch["labels"].to(DEVICE)

            p_logits = model(p_ids, p_mask, task="phishing")
            p_loss = phish_criterion(p_logits, p_labels)

            optimizer.zero_grad()
            p_loss.backward()
            optimizer.step()
            scheduler.step()
            running_phish_loss += p_loss.item()
            phish_steps += 1

        # ── validation ──────────────────────────────────────────────────
        n_val_loss, n_val_f1 = evaluate(model, news_val_loader, news_criterion, "news")
        p_val_loss, p_val_f1 = evaluate(model, phish_val_loader, phish_criterion, "phishing")
        avg_f1 = (n_val_f1 + p_val_f1) / 2.0

        print(
            f"Epoch {epoch}/{EPOCHS}  |  "
            f"News  loss={running_news_loss / max(news_steps, 1):.4f}  val_F1={n_val_f1:.4f}  |  "
            f"Phish loss={running_phish_loss / max(phish_steps, 1):.4f}  val_F1={p_val_f1:.4f}  |  "
            f"avg_F1={avg_f1:.4f}"
        )

        if avg_f1 > best_avg_f1:
            best_avg_f1 = avg_f1
            save_model(model, CHECKPOINT_PATH)
            print(f"  ^ New best checkpoint (avg_F1={best_avg_f1:.4f})\n")
        else:
            print()

    # ── final test evaluation ───────────────────────────────────────────
    print("=" * 60)
    print("Loading best checkpoint for final test evaluation ...")
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=DEVICE))
    model.eval()

    _, news_test_f1 = evaluate(model, news_test_loader, news_criterion, "news")
    _, phish_test_f1 = evaluate(model, phish_test_loader, phish_criterion, "phishing")

    print(f"  News  test F1 (macro) : {news_test_f1:.4f}")
    print(f"  Phish test F1 (macro) : {phish_test_f1:.4f}")
    print(f"  Average test F1       : {(news_test_f1 + phish_test_f1) / 2:.4f}")
    print("=" * 60)


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    train()
