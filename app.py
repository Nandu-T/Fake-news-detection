import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

MIN_WORDS = 50  # change to 20 or 30 if you want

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


st.markdown(
    """
    <style>
    #MainMenu, footer, header {visibility: hidden;}
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #312e81 100%);
    }
    .block-container {max-width: 780px; padding-top: 2.5rem;}
    .hero {text-align: center; margin-bottom: 1.5rem;}
    .hero h1 {
        font-size: 2.8rem; font-weight: 800; margin: 0;
        background: linear-gradient(90deg, #818cf8, #f472b6, #fbbf24);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .hero p {color: #cbd5e1; font-size: 1.05rem; margin-top: .4rem;}
    .stats {display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 1.5rem 0;}
    .stat {
        background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.12);
        border-radius: 16px; padding: 14px; text-align: center; backdrop-filter: blur(8px);
    }
    .stat b {display: block; font-size: 1.4rem; color: #fff;}
    .stat span {font-size: .8rem; color: #94a3b8;}
    .stTextArea label {color: #e2e8f0 !important; font-weight: 600;}
    .stTextArea textarea {
        background: rgba(255,255,255,0.06) !important; color: #f8fafc !important;
        border: 1px solid rgba(255,255,255,0.18) !important; border-radius: 14px !important;
        font-size: 1rem;
    }
    .stButton > button {
        width: 100%; border: 0; border-radius: 14px; padding: .8rem;
        font-size: 1.1rem; font-weight: 700; color: white;
        background: linear-gradient(90deg, #6366f1, #ec4899);
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 24px rgba(236,72,153,0.4); color: white;
    }
    .result {
        text-align: center; padding: 1.6rem; border-radius: 20px; margin: 1.4rem 0 1rem;
        backdrop-filter: blur(8px);
    }
    .result.real {background: rgba(34,197,94,0.15); border: 1px solid #22c55e; color: #4ade80;}
    .result.fake {background: rgba(239,68,68,0.15); border: 1px solid #ef4444; color: #f87171;}
    .r-icon {font-size: 3rem;}
    .r-label {font-size: 2rem; font-weight: 800;}
    .r-conf {font-size: 1rem; opacity: .9; margin-top: .2rem;}
    .bar-row {display: flex; align-items: center; gap: 12px; margin: 10px 0; color: #e2e8f0;}
    .bar-row span {width: 44px; font-weight: 600;}
    .bar-row b {width: 60px; text-align: right;}
    .bar {flex: 1; height: 12px; background: rgba(255,255,255,0.12); border-radius: 99px; overflow: hidden;}
    .fill {height: 100%; border-radius: 99px;}
    .fill.green {background: linear-gradient(90deg, #22c55e, #86efac);}
    .fill.red {background: linear-gradient(90deg, #ef4444, #fca5a5);}
    .foot {text-align: center; color: #94a3b8; font-size: .85rem; margin-top: 2.5rem;}
    .foot a {color: #a5b4fc; text-decoration: none;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <h1>📰 Fake News Detector</h1>
        <p>Paste an English news article and find out if it looks real or fake</p>
    </div>
    <div class="stats">
        <div class="stat"><b>98.3%</b><span>Accuracy</span></div>
        <div class="stat"><b>39,105</b><span>Articles trained</span></div>
        <div class="stat"><b>TF-IDF + LR</b><span>Model</span></div>
    </div>
    """,
    unsafe_allow_html=True,
)

text = st.text_area(
    "Paste the news article here",
    height=220,
    placeholder="Paste the headline and article text here...",
)

if st.button("🔍 Analyze"):
    if len(text.split()) < MIN_WORDS:
        st.warning(f"Please paste a full news article (at least {MIN_WORDS} words).")
    else:
        with st.spinner("Analyzing..."):
            proba = model.predict_proba(vec.transform([clean(text)]))[0]
        fake_p, real_p = proba[0] * 100, proba[1] * 100
        is_real = real_p >= fake_p
        cls = "real" if is_real else "fake"
        icon = "✅" if is_real else "🚨"
        label = "Real News" if is_real else "Fake News"
        conf = max(real_p, fake_p)

        st.markdown(
            f"""
            <div class="result {cls}">
                <div class="r-icon">{icon}</div>
                <div class="r-label">{label}</div>
                <div class="r-conf">Confidence: {conf:.1f}%</div>
            </div>
            <div class="bar-row"><span>Real</span>
                <div class="bar"><div class="fill green" style="width:{real_p:.1f}%"></div></div>
                <b>{real_p:.1f}%</b></div>
            <div class="bar-row"><span>Fake</span>
                <div class="bar"><div class="fill red" style="width:{fake_p:.1f}%"></div></div>
                <b>{fake_p:.1f}%</b></div>
            """,
            unsafe_allow_html=True,
        )

st.markdown(
    """
    <div class="foot">
        Built by Nandu T · <a href="https://github.com/Nandu-T/Fake-news-detection" target="_blank">View code on GitHub</a><br>
        Works on English news articles only, not on messages, emails or opinions. Trained on one news dataset, so it can be wrong on other writing styles. Not a replacement for fact checking.
    </div>
    """,
    unsafe_allow_html=True,
)