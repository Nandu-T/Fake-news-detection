# Fake News Detection using Machine Learning

**Live Demo:** https://nandu-fake-news-detector.streamlit.app

Classifies news articles as Fake or Real using TF-IDF and Logistic Regression, with a Streamlit web app.

## Results
- Accuracy: 98.3%
- Precision / Recall / F1: 0.98 to 0.99 for both classes
- Dataset: Fake and Real News Dataset (Kaggle), 39,105 articles after removing duplicates

## Run locally
1. pip install -r requirements.txt
2. Download the dataset from Kaggle and put Fake.csv and True.csv in the data folder
3. python train.py
4. streamlit run app.py

## Tech
Python, Scikit-learn, NLTK, Pandas, Streamlit