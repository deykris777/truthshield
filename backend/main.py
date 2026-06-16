"""
TruthShield — FastAPI backend.

Loads the trained model + tokenizer at startup and exposes:
  GET  /health    → {"status": "ok"}
  POST /predict   → classification label, confidence, LIME explanations
"""

import os
import sys
from contextlib import asynccontextmanager

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from transformers import DistilBertTokenizerFast

# ── project imports ─────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from ml.model import TruthShield
from ml.lime_explain import explain
from backend.schemas import PredictRequest, PredictResponse

# ── paths & config ──────────────────────────────────────────────────────────
MODEL_PATH = os.path.join(PROJECT_ROOT, "ml", "truthshield.pt")
MODEL_NAME = "distilbert-base-uncased"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Label maps per task
LABEL_MAP = {
    "news": {0: "REAL", 1: "FAKE"},
    "phishing": {0: "SAFE", 1: "PHISHING"},
}

# ── global references (populated at startup) ────────────────────────────────
model: TruthShield | None = None
tokenizer: DistilBertTokenizerFast | None = None


# ═══════════════════════════════════════════════════════════════════════════
# Lifespan (startup / shutdown)
# ═══════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + tokenizer into memory once on startup."""
    global model, tokenizer

    # ── tokenizer ───────────────────────────────────────────────────────
    print(f"[startup] Loading tokenizer ({MODEL_NAME}) ...")
    tokenizer = DistilBertTokenizerFast.from_pretrained(MODEL_NAME)

    # ── model ───────────────────────────────────────────────────────────
    print(f"[startup] Looking for model weights at {MODEL_PATH} ...")
    if not os.path.isfile(MODEL_PATH):
        print(
            f"[startup] WARNING: Checkpoint not found at {MODEL_PATH}. "
            "Server will start in degraded mode -- /predict returns 503 "
            "until training completes."
        )
    else:
        model = TruthShield(model_name=MODEL_NAME)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        model.to(DEVICE)
        model.eval()
        print(f"[startup] Model ready on {DEVICE}.")

    yield  # ── app is running ──

    # cleanup (if needed)
    print("[shutdown] Releasing model resources.")
    model = None
    tokenizer = None


# ═══════════════════════════════════════════════════════════════════════════
# App
# ═══════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="TruthShield API",
    version="1.0.0",
    description="Multi-task fake-news & phishing classifier with LIME explanations.",
    lifespan=lifespan,
)

# ── CORS (allow all origins) ────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════
# Routes
# ═══════════════════════════════════════════════════════════════════════════

@app.get("/health")
async def health():
    """Simple liveness probe."""
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    """
    Classify text as real/fake (news) or safe/phishing (phishing),
    returning the label, confidence, and LIME word-importance scores.
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    task = req.task
    text = req.text

    # ── 1. Tokenize ─────────────────────────────────────────────────────
    try:
        enc = tokenizer(
            text,
            max_length=512,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Tokenization failed: {e}")

    input_ids = enc["input_ids"].to(DEVICE)
    attention_mask = enc["attention_mask"].to(DEVICE)

    # ── 2. Inference (no grad) ──────────────────────────────────────────
    try:
        with torch.no_grad():
            logits = model(input_ids, attention_mask, task=task)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # ── 3. Softmax → label + confidence ─────────────────────────────────
    probs = F.softmax(logits, dim=-1).squeeze(0)
    pred_idx = int(probs.argmax().item())
    confidence = round(float(probs[pred_idx].item()), 4)
    label = LABEL_MAP[task][pred_idx]

    # ── 4. LIME explanation (top 10 words) ──────────────────────────────
    try:
        lime_words = explain(
            text=text,
            model=model,
            tokenizer=tokenizer,
            task=task,
            device=DEVICE,
            num_features=10,
        )
    except Exception as e:
        # Non-fatal: return prediction without explanation on LIME failure
        lime_words = []
        print(f"[warn] LIME explanation failed: {e}")

    return PredictResponse(
        label=label,
        confidence=confidence,
        lime_words=lime_words,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Entrypoint
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
