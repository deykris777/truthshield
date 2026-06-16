"""
TruthShield — Multi-task classifier built on DistilBERT.

Heads:
  • news_head  : real (0) vs fake (1)
  • phish_head : safe (0) vs phishing (1)
"""

import torch
import torch.nn as nn
from transformers import DistilBertModel


class TruthShield(nn.Module):
    """Multi-task classifier with a shared DistilBERT encoder."""

    def __init__(self, model_name: str = "distilbert-base-uncased", dropout: float = 0.3, freeze_encoder: bool = False):
        super().__init__()
        self.encoder = DistilBertModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.news_head = nn.Linear(768, 2)    # real / fake
        self.phish_head = nn.Linear(768, 2)   # safe / phishing

        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task: str = "news",
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            input_ids:      Token IDs           — (batch, seq_len)
            attention_mask:  Attention mask      — (batch, seq_len)
            task:           "news" or "phishing"

        Returns:
            Logits of shape (batch, 2).
        """
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_token = outputs.last_hidden_state[:, 0, :]  # [CLS] representation
        cls_token = self.dropout(cls_token)

        if task == "news":
            return self.news_head(cls_token)
        elif task == "phishing":
            return self.phish_head(cls_token)
        else:
            raise ValueError(f"Unknown task '{task}'. Expected 'news' or 'phishing'.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def save_model(model: TruthShield, path: str) -> None:
    """Save model weights to disk."""
    torch.save(model.state_dict(), path)
    print(f"[ok] Model saved -> {path}")


def load_model(path: str, device: str = "cpu") -> TruthShield:
    """Load model weights from disk."""
    model = TruthShield()
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"[ok] Model loaded <- {path}")
    return model


# ---------------------------------------------------------------------------
# Quick sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    model = TruthShield()
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"TruthShield instantiated successfully.")
    print(f"  Total parameters     : {total_params:,}")
    print(f"  Trainable parameters : {trainable_params:,}")
