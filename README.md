# Spam Email Detection

<p align="justify">An end-to-end <strong>Spam Email Detection</strong> NLP web application built with <strong>Python, Scikit-learn, Flask, HTML, and CSS</strong>. It analyzes email subject lines and message bodies to classify them as <strong>Likely Spam</strong> or <strong>Safe / Genuine</strong> using a leakage-free TF-IDF + Logistic Regression pipeline trained on <strong>4,993 unique Enron emails</strong>, displaying real probability scores, a plain-English safety summary, and the key words that influenced each prediction.</p>

> **Live Demo:** *Deployment URL will be added here once deployed on Render (`render.yaml`: `spam-detect-app`).*

---

## Application Screenshots

### Main Email Content Inspector
![Spam Email Detection Home](screenshots/home-page.png)

### Real Prediction Output — Spam Detected
![Spam Email Detection Spam Output](screenshots/prediction-spam.png)

### Real Prediction Output — Legitimate Email
![Spam Email Detection Ham Output](screenshots/prediction-ham.png)

---

## EDA & Model Evaluation Visualizations

### Exploratory Data Analysis
![Spam Email EDA](screenshots/eda-overview.png)

### Confusion Matrix & ROC Curve
![Spam Email Model Evaluation](screenshots/model-evaluation.png)

---

## Dataset, Cleaning & Preprocessing

- **Source:** `spam_ham_dataset.csv` (Enron Spam/Ham dataset, included locally).
- **Data Cleaning:** Removed `Unnamed: 0` index column and **exact duplicate email texts** → **4,993 unique emails** (`3,994` stratified train / `999` unseen test).
- **Text Preprocessing:** Lowercase normalization, leading `subject:` removal, punctuation stripping, whitespace collapse.
- **Zero Data Leakage:** Text vectorizers (`CountVectorizer` / `TfidfVectorizer`) were fitted **inside scikit-learn `Pipeline`s on training data only**.

---

## Verified Model Performance (Unseen Test Set — 999 Emails)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Tuned LogisticRegression (TF-IDF)** | **98.50%** | **96.33%** | **98.63%** | **97.47%** | **0.9981** |
| LogisticRegression + TF-IDF | 98.00% | 94.75% | 98.63% | 96.66% | 0.9969 |
| Tuned MultinomialNB (CountVec) | 96.50% | 91.35% | 97.27% | 94.21% | 0.9860 |
| MultinomialNB + CountVectorizer | 96.00% | 89.41% | 97.95% | 93.49% | 0.9822 |
| MultinomialNB + TF-IDF | 95.90% | 91.72% | 94.54% | 93.11% | 0.9930 |

**Confusion Matrix (Test Set):** `[[695, 11], [4, 289]]` — only **4 spam emails missed** out of 293.

---

## Workflow Architecture

```text
Raw Email Text -> clean_text() -> TfidfVectorizer (8,000 features, fit on train)
       -> Tuned LogisticRegression -> Spam / Ham Verdict + Probabilities + Top Keywords
```

---

## Technology Stack

- **Language & NLP:** Python, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib
- **Backend:** Flask, Gunicorn
- **Frontend:** Semantic HTML5, Modern CSS3, minimal vanilla JavaScript
- **Deployment Config:** Render (`render.yaml` → `spam-detect-app`)

---

## How to Run Locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser (or set `PORT=5001` to run on another port).

---

**Developed By Er. Kamran Akhter**  
Portfolio: [https://kamranakhter03.github.io/](https://kamranakhter03.github.io/)
