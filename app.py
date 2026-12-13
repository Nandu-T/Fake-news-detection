import re
import joblib
import nltk
import streamlit as st
from nltk.corpus import stopwords

nltk.download("stopwords")
stop = set(stopwords.words("english"))

model = joblib.load("model.pkl")
vec = joblib.load("vectorizer.pkl")

def clean(t):
    t = t.lower()
    t = re.sub(r"reuters", " ", t)
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in stop)

st.title("Fake News Detector")
text = st.text_area("Paste a news article here", height=250)

if st.button("Predict"):
    if text.strip():
        x = vec.transform([clean(text)])
        pred = model.predict(x)[0]
        conf = model.predict_proba(x).max() * 100
        if pred == 1:
            st.success(f"Real News ({conf:.1f}% confidence)")
        else:
            st.error(f"Fake News ({conf:.1f}% confidence)")
    else:
        st.warning("Please enter some text.")