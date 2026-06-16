"""
Download and prepare datasets for TruthShield training.

1. WELFake  → ml/datasets/welface.csv   (columns: text, label  — 0=real, 1=fake)
2. Phishing → ml/datasets/phishing.csv  (columns: text, label  — 0=safe, 1=phishing)

Uses HuggingFace `datasets` library (no Kaggle API key needed).
"""

import os
import pandas as pd
from datasets import load_dataset

DATASETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")
os.makedirs(DATASETS_DIR, exist_ok=True)


def prepare_welfake():
    """Download WELFake and save as welface.csv with correct label mapping."""
    out_path = os.path.join(DATASETS_DIR, "welface.csv")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists.")
        return

    print("[1/2] Downloading WELFake dataset from HuggingFace ...")
    ds = load_dataset("davanstrien/WELFake", split="train")
    df = ds.to_pandas()

    # WELFake labels: 0 = Fake, 1 = Real
    # We need:        0 = Real, 1 = Fake  → flip
    df["label"] = df["label"].map({0: 1, 1: 0})

    # Combine title + text into a single "text" column
    df["text"] = df["title"].fillna("") + " " + df["text"].fillna("")
    df["text"] = df["text"].str.strip()

    # Drop rows with empty text or missing labels
    df = df[df["text"].str.len() > 0].dropna(subset=["label"])
    df = df[["text", "label"]].reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    # Save (cap at 20 000 rows for faster training demo)
    df = df.sample(n=min(20_000, len(df)), random_state=42).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"  [ok] Saved {len(df)} rows -> {out_path}")
    print(f"    Label distribution: {dict(df['label'].value_counts().sort_index())}")


def prepare_phishing():
    """Download phishing email dataset and save as phishing.csv."""
    out_path = os.path.join(DATASETS_DIR, "phishing.csv")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} already exists.")
        return

    print("[2/2] Downloading Phishing email dataset from HuggingFace ...")
    # Try the "ealvaradob/phishing-dataset" (text + label)
    try:
        ds = load_dataset("ealvaradob/phishing-dataset", "emails", split="train")
    except Exception:
        # Fallback: build a small synthetic set so training can proceed
        print("  [!] Primary phishing dataset unavailable, trying fallback ...")
        ds = load_dataset("SetFit/enron_spam", split="train")

    df = ds.to_pandas()

    # Standardise columns
    # Common schemas: (text, label), (email_text, label), (text, label_text)
    text_col = None
    for candidate in ["text", "email_text", "body", "content", "message"]:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        text_col = df.columns[0]

    label_col = None
    for candidate in ["label", "label_text", "is_phishing", "spam"]:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        label_col = df.columns[-1]

    df = df.rename(columns={text_col: "text", label_col: "label"})

    # Ensure labels are int 0/1
    if df["label"].dtype == object:
        unique_labels = df["label"].unique()
        safe_labels = [l for l in unique_labels if "safe" in str(l).lower() or "legit" in str(l).lower() or "ham" in str(l).lower()]
        label_map = {l: 0 for l in safe_labels}
        for l in unique_labels:
            if l not in label_map:
                label_map[l] = 1
        df["label"] = df["label"].map(label_map)

    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].fillna("").astype(str).str.strip()
    df = df[df["text"].str.len() > 0].dropna(subset=["label"])
    df = df[["text", "label"]].reset_index(drop=True)

    # Cap at 20 000
    df = df.sample(n=min(20_000, len(df)), random_state=42).reset_index(drop=True)
    df.to_csv(out_path, index=False)
    print(f"  [ok] Saved {len(df)} rows -> {out_path}")
    print(f"    Label distribution: {dict(df['label'].value_counts().sort_index())}")


if __name__ == "__main__":
    prepare_welfake()
    prepare_phishing()
    print("\n[done] All datasets ready in", DATASETS_DIR)
