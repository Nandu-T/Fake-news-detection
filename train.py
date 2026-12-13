import re
import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

nltk.download("stopwords")
stop = set(stopwords.words("english"))

# 1. Load data
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")
fake["label"] = 0
true["label"] = 1

df = pd.concat([fake, true]).sample(frac=1, random_state=42).reset_index(drop=True)
df["content"] = df["title"] + " " + df["text"]
df = df.drop_duplicates(subset="content")

# 2. Clean text
def clean(t):
    t = t.lower()
    t = re.sub(r"reuters", " ", t)
    t = re.sub(r"http\S+|www\S+", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return " ".join(w for w in t.split() if w not in stop)

df["clean"] = df["content"].apply(clean)

# 3. Split
X_train, X_test, y_train, y_test = train_test_split(
    df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. TF-IDF
vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2))
X_train_v = vec.fit_transform(X_train)
X_test_v = vec.transform(X_test)

# 5. Train
model = LogisticRegression(max_iter=1000)
model.fit(X_train_v, y_train)

# 6. Evaluate
pred = model.predict(X_test_v)
print("Accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=["Fake", "Real"]))

# 7. Save
joblib.dump(model, "model.pkl")
joblib.dump(vec, "vectorizer.pkl")
print("Model saved")