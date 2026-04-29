"""
Streamlit UI — Sentiment Analysis Demo
Run with: streamlit run streamlit_app.py
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import streamlit as st
from app.model import SentimentAnalyzer
from app.utils import validate_text, sanitize_text

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analyzer",
    page_icon="🧠",
    layout="centered",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main { max-width: 720px; margin: auto; }
    .result-box {
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 600;
        margin-top: 1rem;
    }
    .positive { background: #d4edda; color: #155724; border-left: 5px solid #28a745; }
    .negative { background: #f8d7da; color: #721c24; border-left: 5px solid #dc3545; }
    .neutral  { background: #fff3cd; color: #856404; border-left: 5px solid #ffc107; }
    .badge { font-size: 0.85rem; opacity: 0.75; margin-top: 0.3rem; }
</style>
""", unsafe_allow_html=True)


# ── Model (cached so it loads only once) ──────────────────────────────────────
@st.cache_resource
def load_model():
    return SentimentAnalyzer()


# ── UI ─────────────────────────────────────────────────────────────────────────
st.title("🧠 Sentiment Analysis")
st.caption("Powered by DistilBERT · SST-2 · FastAPI backend")

st.markdown("---")

text_input = st.text_area(
    "Enter text to analyze:",
    placeholder="e.g. I loved every moment of this experience!",
    height=140,
)

col1, col2 = st.columns([1, 4])
with col1:
    analyze_btn = st.button("Analyze", use_container_width=True, type="primary")

if analyze_btn:
    if not text_input.strip():
        st.warning("Please enter some text before analyzing.")
    else:
        validation = validate_text(text_input)
        if not validation["valid"]:
            st.error(f"Invalid input: {validation['error']}")
        else:
            clean_text, was_truncated = sanitize_text(text_input)

            with st.spinner("Running inference..."):
                analyzer = load_model()
                result = analyzer.predict(clean_text)

            sentiment = result["sentiment"]
            confidence = result["confidence"]
            css_class = sentiment.lower()

            emoji = {"Positive": "😊", "Negative": "😞", "Neutral": "😐"}.get(sentiment, "")

            st.markdown(f"""
            <div class="result-box {css_class}">
                {emoji} &nbsp; <strong>{sentiment}</strong>
                <div class="badge">Confidence: {confidence:.1%}</div>
            </div>
            """, unsafe_allow_html=True)

            if was_truncated:
                st.info("⚠️ Input was truncated to 1,000 characters for processing.")

            # Confidence bar
            st.markdown("**Confidence Score**")
            st.progress(confidence)

            # Show analysed text
            with st.expander("View analysed text"):
                st.write(clean_text)

st.markdown("---")
st.markdown("""
**About this model**  
Uses [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english) — a lightweight transformer fine-tuned on Stanford Sentiment Treebank v2.  
Neutral is inferred when model confidence falls below 65%.
""")
