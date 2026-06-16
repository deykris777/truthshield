"""
TruthShield — Pydantic request / response schemas for the FastAPI backend.
"""

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    """Incoming prediction request."""
    text: str = Field(..., min_length=1, description="The text to classify.")
    task: str = Field(
        ...,
        pattern=r"^(news|phishing)$",
        description='Task head to use: "news" or "phishing".',
    )


class PredictResponse(BaseModel):
    """Prediction result with LIME explanations."""
    label: str = Field(..., description="Predicted label (REAL/FAKE or SAFE/PHISHING).")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Softmax confidence.")
    lime_words: list[list] = Field(
        ...,
        description="Top-10 LIME word-importance pairs [[word, score], …].",
    )
