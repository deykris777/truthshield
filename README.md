<div align="center">

# 🛡️ TruthShield

### Fake News Detection, Powered by Machine Learning & Explainable AI

*Don't just flag misinformation — understand it.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](#-license)

</div>

---

## ✨ Overview

**TruthShield** is a machine learning system that classifies news content as reliable or misleading — and then *explains why*. Instead of returning a black-box verdict, it uses **LIME** and **SHAP** to highlight exactly which words and phrases drove the model's decision, making its predictions transparent and auditable.

The project is split into three focused layers:

| Layer | Purpose |
|---|---|
| 🧠 **ML Core** | Model training, inference, and explainability |
| ⚙️ **Backend** | FastAPI service exposing predictions over a REST API |
| 🖥️ **Frontend** | Streamlit app for interactive, human-friendly classification |

---

## 🚀 Features

- 🔍 **ML-powered classification** — built on `transformers` and `torch` for high-quality text understanding
- 💡 **Explainable predictions** — LIME and SHAP surface *why* a piece of content was flagged
- ⚡ **REST API** — a lightweight FastAPI backend ready to integrate into other tools
- 🎛️ **Interactive UI** — a Streamlit frontend for quick, no-code testing
- 📊 **Visual insights** — Matplotlib-driven charts for model behavior and explanations

---

## 🗂️ Project Structure

```
truthshield/
├── ml/
│   ├── model.py          # Model architecture definition
│   ├── train.py          # Training pipeline
│   ├── predict.py        # Inference utilities
│   └── lime_explain.py   # LIME-based explainability
├── backend/
│   ├── main.py            # FastAPI backend server
│   └── schemas.py         # Pydantic request/response schemas
├── frontend/
│   └── app.py              # Streamlit frontend application
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🧰 Tech Stack

<div align="center">

| Category | Tools |
|---|---|
| **ML / NLP** | `torch` · `transformers` · `datasets` · `scikit-learn` |
| **Explainability** | `lime` · `shap` |
| **Data** | `pandas` · `numpy` |
| **API** | `fastapi` · `uvicorn` |
| **UI** | `streamlit` |
| **Visualization** | `matplotlib` |

</div>

---

## ⚡ Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/deykris777/truthshield.git
cd truthshield
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the model *(optional — if no pretrained model is included)*

```bash
python ml/train.py
```

### 4. Launch the backend API

```bash
uvicorn backend.main:app --reload
```

### 5. Launch the frontend app

```bash
streamlit run frontend/app.py
```

---

## 🧭 Roadmap

- [ ] Pretrained model release
- [ ] Dockerized deployment
- [ ] Multi-language support
- [ ] Browser extension for real-time checking

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome!
Feel free to open an [issue](https://github.com/deykris777/truthshield/issues) or submit a pull request.

---

## 📄 License

This project currently has no license specified. Consider adding one (e.g. MIT) to clarify how others can use your code.

---

<div align="center">

Made with ❤️ to fight misinformation, one prediction at a time.

</div>
