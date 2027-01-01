# Veritas · Fake News Detection

An end-to-end NLP machine learning web app that classifies news headlines and articles as **Real** or **Fake** using TF-IDF vectorization and a **Linear SVM** classifier.

## Features
- **Wire-Dateline Cleanup:** Strips URLs, HTML, digits, stopwords, and source datelines (`Reuters`, `AP`, `AFP`, `UPI`) to reduce leakage.
- **Model Explainability:** Surfaces the top token-level TF-IDF drivers pushing each prediction toward Real or Fake directly from the `LinearSVC` weights.
- **Decision Margin Gauge:** Visualizes the SVM decision boundary instead of uncalibrated probabilities.
- **Demo-Ready UI:** Includes one-click sample presets, word/character counters, preprocessed token inspection, and a session check history.

## Project Structure
```text
├── app.py                   # Streamlit web app (Veritas Newsroom Verifier)
├── src/
│   └── preprocess.py        # Text cleaning and preprocessing pipeline
├── notebook/
│   └── train_model.ipynb    # EDA, model comparison, confusion matrix & serialization
├── models/
│   ├── model.pkl            # Trained LinearSVC model
│   └── vectorizer.pkl       # Fitted TF-IDF vectorizer (1–2 n-grams, 10k features)
├── requirements.txt
└── .gitignore
