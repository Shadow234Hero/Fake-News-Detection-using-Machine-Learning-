import sys
from datetime import datetime
from pathlib import Path
import joblib
import numpy as np
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.preprocess import clean_text

SAMPLES = {
    "Real (Reuters)": (
        "WASHINGTON (Reuters) - Lawmakers reached a bipartisan agreement on Tuesday "
        "to fund infrastructure repairs across twelve states after weeks of committee hearings."
    ),
    "Fake / Clickbait": (
        "SHOCKING EXPOSE: Secret memo reveals what elites NEVER wanted you to know "
        "about overnight bank freezes—share before it gets deleted!!!"
    ),
    "Headline Only": "Central bank holds interest rates steady amid cooling inflation data.",
}

st.set_page_config(
    page_title="Veritas · Fake News Detector",
    page_icon="🗞️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 2.6rem; padding-bottom: 2.5rem; max-width: 1140px; }
        [data-testid="stSidebar"] [data-testid="stMetricValue"] { font-size: 1.35rem; }

        .title-row { margin-bottom: 1.25rem; }
        .title-row h1 { font-size: 2.25rem; font-weight: 700; margin: 0 0 0.25rem 0; letter-spacing: -0.02em; }
        .title-row p { color: #94a3b8; margin: 0; font-size: 0.98rem; }

        .verdict-box { border-radius: 14px; padding: 1.15rem 1.25rem; margin-bottom: 1rem; }
        .verdict-real { background: rgba(16, 185, 129, 0.14); border: 1px solid rgba(52, 211, 153, 0.45); }
        .verdict-fake { background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(251, 113, 133, 0.45); }
        .verdict-tag { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; }
        .verdict-title { font-size: 1.65rem; font-weight: 700; margin: 0.2rem 0; }
        .verdict-sub { color: #cbd5e1; font-size: 0.9rem; }

        .meter {
            height: 8px;
            border-radius: 999px;
            background: linear-gradient(90deg, #f43f5e 0%, #334155 50%, #10b981 100%);
            position: relative;
            margin: 0.9rem 0 0.35rem 0;
        }
        .meter-dot {
            position: absolute;
            top: -4px;
            width: 16px;
            height: 16px;
            border-radius: 50%;
            background: #f8fafc;
            border: 3px solid #0f172a;
            transform: translateX(-50%);
        }
        .meter-scale { display: flex; justify-content: space-between; font-size: 0.76rem; color: #94a3b8; }

        .chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin: 0.45rem 0 0.75rem 0; }
        .chip { padding: 0.22rem 0.6rem; border-radius: 999px; font-size: 0.78rem; font-weight: 500; }
        .chip-r { background: rgba(16, 185, 129, 0.16); color: #a7f3d0; border: 1px solid rgba(52, 211, 153, 0.35); }
        .chip-f { background: rgba(244, 63, 94, 0.16); color: #fecdd3; border: 1px solid rgba(251, 113, 133, 0.35); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    return (
        joblib.load(ROOT_DIR / "models" / "model.pkl"),
        joblib.load(ROOT_DIR / "models" / "vectorizer.pkl"),
    )


def top_drivers(model, vectorizer, tfidf_row, top_n=5):
    if not hasattr(model, "coef_"):
        return [], []
    contrib = tfidf_row.multiply(model.coef_[0]).toarray()[0]
    nz = np.flatnonzero(contrib)
    if len(nz) == 0:
        return [], []
    vocab = vectorizer.get_feature_names_out()
    pairs = [(vocab[i], float(contrib[i])) for i in nz]
    real = sorted([p for p in pairs if p[1] > 0], key=lambda x: x[1], reverse=True)[:top_n]
    fake = sorted([p for p in pairs if p[1] < 0], key=lambda x: x[1])[:top_n]
    return real, fake


if "draft_text" not in st.session_state:
    st.session_state.draft_text = SAMPLES["Real (Reuters)"]
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "history" not in st.session_state:
    st.session_state.history = []

model, vectorizer = load_artifacts()

with st.sidebar:
    st.markdown("### Model Card")
    st.write("**Linear SVM** (TF-IDF 1–2 n-grams)")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy", "99.6%")
    c2.metric("F1 Score", "0.996")
    st.divider()
    st.caption("Preprocesses URLs, HTML, digits, stopwords, and Reuters/wire datelines before inference.")
    if st.session_state.history and st.button("Clear History", use_container_width=True):
        st.session_state.history = []
        st.rerun()

st.markdown(
    """
    <div class="title-row">
        <h1>Veritas Newsroom Verifier</h1>
        <p>Fake news classification with wire-dateline cleanup and Linear SVM token attributions.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([1.15, 0.95], gap="large")

with left:
    with st.container(border=True):
        st.markdown("**Presets**")
        p_cols = st.columns(len(SAMPLES))
        for col, (label, text) in zip(p_cols, SAMPLES.items()):
            if col.button(label, use_container_width=True):
                st.session_state.draft_text = text
                st.rerun()

        user_text = st.text_area(
            "News text",
            key="draft_text",
            height=220,
            label_visibility="collapsed",
            placeholder="Paste a headline or article...",
        )

        st.caption(f"{len(user_text.split())} words · {len(user_text)} characters")

        a1, a2 = st.columns([2, 1])
        run_btn = a1.button("Run Verification", type="primary", use_container_width=True)
        if a2.button("Clear", use_container_width=True):
            st.session_state.draft_text = ""
            st.session_state.last_result = None
            st.rerun()

if run_btn:
    if not user_text.strip():
        st.toast("Paste some text first.")
    else:
        cleaned = clean_text(user_text)
        if not cleaned.strip():
            st.toast("No tokens left after cleaning.")
        else:
            vec = vectorizer.transform([cleaned])
            pred = int(model.predict(vec)[0])
            margin = float(model.decision_function(vec)[0]) if hasattr(model, "decision_function") else 0.0
            real_d, fake_d = top_drivers(model, vectorizer, vec)
            result = {
                "pred": pred,
                "margin": margin,
                "cleaned": cleaned,
                "real_d": real_d,
                "fake_d": fake_d,
            }
            st.session_state.last_result = result
            st.session_state.history.insert(
                0,
                {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "verdict": "REAL" if pred == 1 else "FAKE",
                    "margin": round(margin, 3),
                    "text": user_text.strip().replace("\n", " ")[:70],
                },
            )
            st.session_state.history = st.session_state.history[:8]

with right:
    with st.container(border=True):
        res = st.session_state.last_result
        if res is None:
            st.markdown("### Result")
            st.caption("Pick a preset or paste text, then click **Run Verification**.")
        else:
            is_real = res["pred"] == 1
            box_cls = "verdict-real" if is_real else "verdict-fake"
            tag_color = "#6ee7b7" if is_real else "#fda4af"
            title_txt = "Likely REAL News" if is_real else "Likely FAKE News"
            pct = float(np.clip(50.0 + np.tanh(res["margin"] / 1.5) * 48.0, 2.0, 98.0))

            st.markdown(
                f"""
                <div class="verdict-box {box_cls}">
                    <div class="verdict-tag" style="color:{tag_color};">Linear SVM Verdict</div>
                    <div class="verdict-title">{title_txt}</div>
                    <div class="verdict-sub">Decision margin: <strong>{res["margin"]:+.3f}</strong></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                f"""
                <div class="meter"><div class="meter-dot" style="left:{pct:.1f}%;"></div></div>
                <div class="meter-scale"><span>Fake</span><span>0.0</span><span>Real</span></div>
                """,
                unsafe_allow_html=True,
            )

            if res["real_d"] or res["fake_d"]:
                st.markdown("**Top Token Drivers**")
                if res["real_d"]:
                    html = "".join(f'<span class="chip chip-r">{t} ({v:+.2f})</span>' for t, v in res["real_d"])
                    st.markdown(f'<div class="chips">{html}</div>', unsafe_allow_html=True)
                if res["fake_d"]:
                    html = "".join(f'<span class="chip chip-f">{t} ({v:+.2f})</span>' for t, v in res["fake_d"])
                    st.markdown(f'<div class="chips">{html}</div>', unsafe_allow_html=True)

            with st.expander("Preprocessed text"):
                st.code(res["cleaned"], language="text")

if st.session_state.history:
    st.write("")
    with st.container(border=True):
        st.markdown("**Session History**")
        st.dataframe(st.session_state.history, use_container_width=True, hide_index=True)