# Spam Email Detection — Machine Learning Web App

An end-to-end **Spam Email Detection** system built with **Python, Scikit-learn, Flask, and HTML/CSS**. It classifies emails as **Spam** or **Legitimate (Not Spam)** using a leakage-free NLP pipeline, returning exact class probabilities and top trigger keywords detected in the message.

---

## Key Improvements

- **Zero Data Leakage**: Removed duplicate emails before splitting; fitted `CountVectorizer` / `TfidfVectorizer` strictly inside scikit-learn `Pipeline`s on **training data only**.
- **Local Reproducibility**: Replaced the hardcoded Google Colab Drive path with the local `spam_ham_dataset.csv`.
- **Model Comparison & Tuning**: Compared Naive Bayes and Logistic Regression (CountVectorizer vs TF-IDF) with 5-fold `GridSearchCV` hyperparameter tuning.
- **Working Flask App**: Moved `index.html` into `templates/`, added saved `model.pkl` + `vectorizer.pkl`, probability bars, sample test buttons, keyword explanations, `/health` endpoint, `requirements.txt`, and `render.yaml`.

---

## Verified Model Performance (Unseen Test Set — 999 Emails)

Dataset cleaned from duplicate email texts → **4,993 unique emails** (`3,994` train / `999` stratified test).

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Tuned LogisticRegression (TF-IDF)** ⭐ | **98.50%** | **96.33%** | **98.63%** | **97.47%** | **0.9981** |
| LogisticRegression + TF-IDF | 98.00% | 94.75% | 98.63% | 96.66% | 0.9969 |
| Tuned MultinomialNB (CountVec) | 96.50% | 91.35% | 97.27% | 94.21% | 0.9860 |
| MultinomialNB + CountVectorizer | 96.00% | 89.41% | 97.95% | 93.49% | 0.9822 |
| MultinomialNB + TF-IDF | 95.90% | 91.72% | 94.54% | 93.11% | 0.9930 |

**Confusion Matrix (`Tuned LogisticRegression (TF-IDF)`):**
- Legitimate correctly classified: **695** | False Positives: **11**
- Spam correctly detected: **289** | Spam missed (False Negatives): **4**

---

## Project Structure

```text
Spam-Email-Detection/
├── templates/
│   └── index.html                                       # Modern responsive HTML/CSS UI
├── Machine_Learning_Based_Spam_Detection_System.ipynb   # Executed beginner-friendly notebook
├── spam_ham_dataset.csv                                 # Enron spam/ham dataset
├── model.pkl                                            # Trained LogisticRegression model
├── vectorizer.pkl                                       # Fitted TfidfVectorizer
├── model_metrics.json                                   # Saved evaluation metrics
├── app.py                                               # Flask web app & JSON API
├── requirements.txt                                     # Production dependencies
├── render.yaml                                          # Render deployment blueprint
└── README.md
```

---

## How to Run Locally

```bash
git clone https://github.com/kamranakhter03/Spam-Email-Detection.git
cd Spam-Email-Detection
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## Author

**Mohammad Kamran Akhter**
- GitHub: https://github.com/kamranakhter03
- LinkedIn: https://www.linkedin.com/in/kamranakhter03/
