import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

nltk.download("stopwords", quiet=True)
stop = set(stopwords.words("english"))


@st.cache_resource
def load():
    return joblib.load("model.pkl"), joblib.load("vectorizer.pkl")


model, vec = load()


def clean(t):
    t = t.lower()
    t = re.sub(r"reuters", " ", t)
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in stop)


REAL = (
    "The Senate voted on Tuesday to approve a new budget bill after weeks of "
    "negotiations between Republican and Democratic leaders, officials said. "
    "The legislation now heads to the House for a final vote."
)
FAKE = (
    "BREAKING!!! You won't believe what they are hiding from you! Shocking "
    "secret exposed, share this before it gets deleted!"
)


def set_text(v):
    st.session_state["text"] = v


st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; max-width: 760px;}
    .title {font-size: 2.4rem; font-weight: 800; text-align: center;
            background: linear-gradient(90deg, #6366f1, #ec4899);
            -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
    .subtitle {text-align: center; color: #9ca3af; margin-bottom: 1.5rem;}
    .result {padding: 1.2rem; border-radius: 14px; text-align: center;
             font-size: 1.6rem; font-weight: 700; margin: 1rem 0;}
    .real {background: rgba(34,197,94,0.15); border: 1px solid #22c55e; color: #22c55e;}
    .fake {background: rgba(239,68,68,0.15); border: 1px solid #ef4444; color: #ef4444;}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("About")
    st.write("Classifies news articles as Fake or Real using TF-IDF and Logistic Regression.")
    st.metric("Accuracy", "98.3%")
    st.metric("Training articles", "39,105")
    st.markdown("[View code on GitHub](https://github.com/Nandu-T/Fake-news-detection)")
    st.caption(
        "Trained on one news dataset, so it can be wrong on other writing styles. "
        "Not a substitute for fact checking."
    )

st.markdown('<div class="title">📰 Fake News Detector</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Paste a news article and check if it looks real or fake</div>',
    unsafe_allow_html=True,
)

c1, c2 = st.columns(2)
c1.button("Try a real example", on_click=set_text, args=(REAL,), use_container_width=True)
c2.button("Try a fake example", on_click=set_text, args=(FAKE,), use_container_width=True)

text = st.text_area(
    "Paste a news article here",
    key="text",
    height=220,
    placeholder="Paste the headline and article text here...",
)

if st.button("🔍 Analyze", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter some text.")
    else:
        with st.spinner("Analyzing..."):
            proba = model.predict_proba(vec.transform([clean(text)]))[0]
        fake_p, real_p = proba[0] * 100, proba[1] * 100

        if real_p >= fake_p:
            st.markdown('<div class="result real">✅ Real News</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="result fake">🚨 Fake News</div>', unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        m1.metric("Real probability", f"{real_p:.1f}%")
        m2.metric("Fake probability", f"{fake_p:.1f}%")
        st.progress(int(real_p))