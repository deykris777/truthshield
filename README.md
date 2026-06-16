# TruthShield

A fake news detection system with ML-powered classification and explainability.

## Project Structure

```
truthshield/
├── ml/
│   ├── model.py          # Model architecture definition
│   ├── train.py          # Training pipeline
│   ├── predict.py        # Inference utilities
│   └── lime_explain.py   # LIME-based explainability
├── backend/
│   ├── main.py           # FastAPI backend server
│   └── schemas.py        # Pydantic request/response schemas
├── frontend/
│   └── app.py            # Streamlit frontend application
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

```bash
pip install -r requirements.txt
```
