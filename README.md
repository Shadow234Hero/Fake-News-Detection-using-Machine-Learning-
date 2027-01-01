# Veritas · Fake News Detection

An end-to-end NLP machine learning web app that classifies news headlines and articles as **Real** or **Fake** using TF-IDF vectorization and a **Linear SVM** classifier.

**Live Demo:** [https://shadow234hero-fake-news-detection-using-machine-lear-app-uumtgs.streamlit.app/](https://shadow234hero-fake-news-detection-using-machine-lear-app-uumtgs.streamlit.app/)

## Features
- **Wire-Dateline Cleanup:** Strips URLs, HTML, digits, stopwords, and source datelines (`Reuters`, `AP`, `AFP`, `UPI`) to reduce source leakage.
- **Model Explainability:** Displays the top token-level TF-IDF drivers pushing each prediction toward Real or Fake directly from the `LinearSVC` weights.
- **Decision Margin Gauge:** Visualizes the SVM decision margin rather than uncalibrated probabilities.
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
```

## Dataset
This project uses the **ISOT Fake News Dataset** (`Fake.csv` and `True.csv`). Raw CSVs are excluded from the repository to keep it lightweight. Pre-trained model artifacts are already included in `models/`, so the app runs immediately without downloading the dataset.

## Model Performance
Results from `notebook/train_model.ipynb`:

| Model | Accuracy | Precision | Recall | F1 Score |
| :--- | :---: | :---: | :---: | :---: |
| **Linear SVM** | **0.996164** | **0.995060** | **0.997877** | **0.996466** |
| SGD Classifier | 0.995908 | 0.993895 | 0.998585 | 0.996234 |
| Random Forest | 0.995652 | 0.994590 | 0.997405 | 0.995995 |
| Logistic Regression | 0.991560 | 0.988299 | 0.996226 | 0.992246 |
| Multinomial NB | 0.960614 | 0.963671 | 0.963671 | 0.963671 |

## Run Locally
```bash
git clone [https://github.com/Shadow234Hero/Fake-News-Detection-using-Machine-Learning-.git](https://github.com/Shadow234Hero/Fake-News-Detection-using-Machine-Learning-.git)
cd Fake-News-Detection-using-Machine-Learning-
pip install -r requirements.txt
streamlit run app.py
```

## Tech Stack
Python · Pandas · Scikit-Learn · NLTK · Joblib · Streamlit
