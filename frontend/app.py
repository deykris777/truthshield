"""
TruthShield — Streamlit frontend.

Launch:  streamlit run frontend/app.py  (from project root)
Requires the FastAPI backend running on http://localhost:8000.
"""

import html
import streamlit as st
import requests
import pandas as pd

# ── page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="TruthShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_URL = "http://localhost:8000"


# ═══════════════════════════════════════════════════════════════════════════
# Custom CSS
# ═══════════════════════════════════════════════════════════════════════════

st.markdown(
    """
    <style>
    /* ── global ──────────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── header ──────────────────────────────────────────────────────── */
    .hero-title {
        font-size: 3rem;
        font-weight: 800;
        background: linear-gradient(135deg, #6366f1, #06b6d4, #10b981);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
        letter-spacing: -1px;
    }
    .hero-sub {
        font-size: 1.15rem;
        color: #94a3b8;
        margin-top: -4px;
        margin-bottom: 28px;
    }

    /* ── verdict badges ──────────────────────────────────────────────── */
    .verdict-safe {
        background: linear-gradient(135deg, #065f46, #059669);
        color: #d1fae5;
        font-size: 1.6rem;
        font-weight: 700;
        text-align: center;
        padding: 18px 0;
        border-radius: 14px;
        margin: 12px 0;
        letter-spacing: 2px;
        box-shadow: 0 4px 24px rgba(16,185,129,0.25);
    }
    .verdict-threat {
        background: linear-gradient(135deg, #7f1d1d, #dc2626);
        color: #fee2e2;
        font-size: 1.6rem;
        font-weight: 700;
        text-align: center;
        padding: 18px 0;
        border-radius: 14px;
        margin: 12px 0;
        letter-spacing: 2px;
        box-shadow: 0 4px 24px rgba(220,38,38,0.25);
    }

    /* ── confidence meter ────────────────────────────────────────────── */
    .conf-label {
        font-size: 0.85rem;
        color: #94a3b8;
        margin-bottom: 2px;
    }
    .conf-value {
        font-size: 1.5rem;
        font-weight: 700;
        color: #e2e8f0;
    }

    /* ── LIME highlight block ────────────────────────────────────────── */
    .lime-box {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 20px 24px;
        line-height: 2;
        font-size: 0.95rem;
        color: #e2e8f0;
        margin: 8px 0 16px 0;
        word-wrap: break-word;
    }

    /* ── sidebar ─────────────────────────────────────────────────────── */
    .sidebar-section {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 16px;
        margin-bottom: 14px;
    }
    .sidebar-section h4 {
        margin-top: 0;
        color: #e2e8f0;
    }
    .sidebar-section p, .sidebar-section li {
        color: #94a3b8;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/shield.png", width=64)
    st.markdown("### 🛡️ TruthShield")
    st.caption("v1.0.0")
    st.divider()

    st.markdown(
        """
        <div class="sidebar-section">
            <h4>🤖 Model Info</h4>
            <p>
                <b>Encoder:</b> DistilBERT-base-uncased<br>
                <b>Params:</b> ~66 M<br>
                <b>Heads:</b> News (real/fake) · Phishing (safe/phishing)<br>
                <b>Explainability:</b> LIME
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-section">
            <h4>📖 How to Use</h4>
            <ol>
                <li>Pick the <b>Fake News</b> or <b>Phishing</b> tab.</li>
                <li>Paste your article or email text.</li>
                <li>Click <b>Analyze</b>.</li>
                <li>Review the verdict, confidence score, and
                    highlighted words that influenced the decision.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sidebar-section">
            <h4>🔗 Links</h4>
            <p>
                <a href="https://github.com/your-org/truthshield" target="_blank">
                    GitHub Repository ↗
                </a>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _call_api(text: str, task: str) -> dict | None:
    """POST to the FastAPI backend and return the JSON response."""
    try:
        resp = requests.post(
            f"{API_URL}/predict",
            json={"text": text, "task": task},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()
    except requests.ConnectionError:
        st.error("⚠️ Cannot reach the backend. Is `uvicorn` running on port 8000?")
    except requests.HTTPError as e:
        st.error(f"⚠️ Backend error: {e.response.status_code} — {e.response.text}")
    except Exception as e:
        st.error(f"⚠️ Unexpected error: {e}")
    return None


def _lime_highlight_html(text: str, lime_words: list[list]) -> str:
    """
    Build an HTML string where words matched by LIME are highlighted.

    - Positive score (threat signal)  → red background
    - Negative score (safe signal)    → green background
    - Intensity scaled by absolute score
    """
    word_map: dict[str, float] = {}
    for word, score in lime_words:
        # LIME may return lower-cased words; store both forms
        word_map[word.lower()] = score

    max_abs = max((abs(s) for _, s in lime_words), default=1.0) or 1.0

    tokens = text.split()
    parts: list[str] = []

    for token in tokens:
        clean = token.strip(".,!?;:\"'()[]{}").lower()
        score = word_map.get(clean)

        if score is not None:
            intensity = min(abs(score) / max_abs, 1.0)
            alpha = 0.15 + 0.65 * intensity  # range 0.15 – 0.80

            if score > 0:
                bg = f"rgba(239,68,68,{alpha:.2f})"   # red
                border = "rgba(239,68,68,0.5)"
            else:
                bg = f"rgba(34,197,94,{alpha:.2f})"    # green
                border = "rgba(34,197,94,0.5)"

            escaped = html.escape(token)
            parts.append(
                f'<span style="background:{bg}; border-bottom:2px solid {border}; '
                f'padding:2px 4px; border-radius:4px;" '
                f'title="LIME score: {score:.4f}">{escaped}</span>'
            )
        else:
            parts.append(html.escape(token))

    return " ".join(parts)


def _render_results(result: dict, text: str) -> None:
    """Render verdict, confidence, LIME highlights and bar chart."""
    label = result["label"]
    confidence = result["confidence"]
    lime_words = result["lime_words"]

    # ── verdict badge ───────────────────────────────────────────────────
    is_safe = label in ("REAL", "SAFE")
    badge_class = "verdict-safe" if is_safe else "verdict-threat"
    icon = "✅" if is_safe else "🚨"
    st.markdown(
        f'<div class="{badge_class}">{icon}  {label}</div>',
        unsafe_allow_html=True,
    )

    # ── confidence ──────────────────────────────────────────────────────
    st.markdown('<p class="conf-label">Confidence</p>', unsafe_allow_html=True)
    cols = st.columns([3, 1])
    with cols[0]:
        st.progress(confidence)
    with cols[1]:
        st.markdown(
            f'<span class="conf-value">{confidence * 100:.1f}%</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    # ── LIME highlighted text ───────────────────────────────────────────
    st.subheader("🔍 Word-Level Explanation")
    st.caption(
        "🟥 Red = pushes toward threat · 🟩 Green = pushes toward safe  "
        "(hover a word to see its score)"
    )

    highlighted = _lime_highlight_html(text, lime_words)
    st.markdown(
        f'<div class="lime-box">{highlighted}</div>',
        unsafe_allow_html=True,
    )

    # ── bar chart ───────────────────────────────────────────────────────
    if lime_words:
        st.subheader("📊 Top LIME Feature Scores")
        df = pd.DataFrame(lime_words, columns=["Word", "Score"])
        df = df.set_index("Word").sort_values("Score")

        # Streamlit native bar chart (horizontal-ish via column chart)
        st.bar_chart(df, horizontal=True, color=["#6366f1"])


# ═══════════════════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════════════════

st.markdown('<p class="hero-title">🛡️ TruthShield</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-sub">AI-powered misinformation &amp; phishing detector</p>',
    unsafe_allow_html=True,
)


# ═══════════════════════════════════════════════════════════════════════════
# Tabs
# ═══════════════════════════════════════════════════════════════════════════

tab_news, tab_phish = st.tabs(["📰 Fake News Detector", "🎣 Phishing Detector"])

# ── Fake News tab ───────────────────────────────────────────────────────────
with tab_news:
    st.markdown("#### Paste an article or headline below")
    news_text = st.text_area(
        "Article text",
        height=200,
        placeholder="Enter a news article or headline to verify …",
        key="news_input",
        label_visibility="collapsed",
    )
    news_btn = st.button("🔎  Analyze", key="news_btn", type="primary", use_container_width=True)

    if news_btn:
        if not news_text.strip():
            st.warning("Please paste some text first.")
        else:
            with st.spinner("Running inference + LIME explanation …"):
                result = _call_api(news_text, task="news")
            if result:
                _render_results(result, news_text)

# ── Phishing tab ────────────────────────────────────────────────────────────
with tab_phish:
    st.markdown("#### Paste an email or message below")
    phish_text = st.text_area(
        "Email / message text",
        height=200,
        placeholder="Paste a suspicious email or SMS to check …",
        key="phish_input",
        label_visibility="collapsed",
    )
    phish_btn = st.button("🔎  Analyze", key="phish_btn", type="primary", use_container_width=True)

    if phish_btn:
        if not phish_text.strip():
            st.warning("Please paste some text first.")
        else:
            with st.spinner("Running inference + LIME explanation …"):
                result = _call_api(phish_text, task="phishing")
            if result:
                _render_results(result, phish_text)
