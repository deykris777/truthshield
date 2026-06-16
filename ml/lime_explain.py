"""
TruthShield — LIME text explainability helper.

Wraps LimeTextExplainer so both the backend and notebooks can reuse
the same explanation logic.
"""

import numpy as np
import torch
import torch.nn.functional as F
from lime.lime_text import LimeTextExplainer
from transformers import DistilBertTokenizerFast

from ml.model import TruthShield


def _build_predict_fn(
    model: TruthShield,
    tokenizer: DistilBertTokenizerFast,
    task: str,
    device: torch.device,
):
    """
    Return a function that LIME can call.

    LIME passes a list[str] of perturbed texts and expects back an
    ndarray of shape (n_samples, n_classes) with class probabilities.
    """

    def predict_proba(texts: list[str]) -> np.ndarray:
        enc = tokenizer(
            list(texts),
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)

        with torch.no_grad():
            logits = model(input_ids, attention_mask, task=task)
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        return probs

    return predict_proba


def explain(
    text: str,
    model: TruthShield,
    tokenizer: DistilBertTokenizerFast,
    task: str,
    device: torch.device,
    num_features: int = 10,
    num_samples: int = 200,
) -> list[list]:
    """
    Run LIME on *text* and return the top-N word-importance pairs.

    Returns:
        [[word, score], …]  sorted by absolute importance descending.
    """
    explainer = LimeTextExplainer(class_names=["class_0", "class_1"])
    predict_fn = _build_predict_fn(model, tokenizer, task, device)

    explanation = explainer.explain_instance(
        text,
        predict_fn,
        num_features=num_features,
        num_samples=num_samples,
    )

    # explanation.as_list() → [(word, weight), …]
    word_scores = [[word, round(float(score), 6)] for word, score in explanation.as_list()]
    return word_scores
