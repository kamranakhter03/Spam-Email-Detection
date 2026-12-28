# MailShield — Spam Email Detection Web App

An end-to-end **Spam Email Detection** web application built with **Python, Scikit-learn, Flask, and clean HTML/CSS**. It classifies emails as **Spam** or **Legitimate (Not Spam)** using a leakage-free TF-IDF + Logistic Regression pipeline, showing exact class probabilities and the key terms influencing each prediction.

*(Configured Render service name in `render.yaml`: `mailshield-ml` — deploy via Render Blueprint)*

---

## Application Screenshots

### Main Input Interface
![MailShield Home Page](screenshots/home-page.png)

### Real Prediction Output — Spam Detected
![MailShield Spam Prediction](screenshots/prediction-spam.png)

### Real Prediction Output — Legitimate Email (Ham)
![MailShield Ham Prediction](screenshots/prediction-ham.png)

---

## Key Features

- **Clean Enterprise UI (`templates/index.html`)**: Minimal white SaaS layout with live word/character counter, 4 sample test buttons, probability bars, confidence pill, and detected trigger keywords.
- **Zero Data Leakage**: Removed duplicate emails before splitting; fitted `CountVectorizer` / `TfidfVectorizer` strictly inside scikit-learn `Pipeline`s on **training data only**.
- **Model Comparison & Tuning**: Compared 5 Naive Bayes and Logistic Regression pipelines with 5-fold `GridSearchCV` hyperparameter tuning.
- **Production-Ready API (`app.py`)**: Includes `GET /`, `POST /predict` (JSON & form), `GET /health`, `model.pkl`, `vectorizer.pkl`, `requirements.txt`, and `render.yaml`.

---

## Verified Model Performance (Unseen Test Set — 999 Emails)

Dataset cleaned from duplicate email texts → **4,993 unique Enron emails** (`3,994` train / `999` stratified test).

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Tuned LogisticRegression (TF-IDF)** | **98.50%** | **96.33%** | **98.63%** | **97.47%** | **0.9981** |
| LogisticRegression + TF-IDF | 98.00% | 94.75% | 98.63% | 96.66% | 0.9969 |
| Tuned MultinomialNB (CountVec) | 96.50% | 91.35% | 97.27% | 94.21% | 0.9860 |
| MultinomialNB + CountVectorizer | 96.00% | 89.41% | 97.95% | 93.49% | 0.9822 |
| MultinomialNB + TF-IDF | 95.90% | 91.72% | 94.54% | 93.11% | 0.9930 |

**Confusion Matrix (`Tuned LogisticRegression (TF-IDF)`):**
- Legitimate correctly classified: **695** | False Positives: **11**
- Spam correctly detected: **289** | Spam missed (False Negatives): **4**

---

## Technology Stack

- **Language:** Python
- **ML & NLP:** Scikit-learn (TF-IDF, Logistic Regression, MultinomialNB, GridSearchCV), Pandas, NumPy, Joblib
- **Backend:** Flask, Gunicorn
- **Frontend:** Semantic HTML5, Modern CSS3, minimal vanilla JavaScript
- **Deployment:** Render (`render.yaml` with `name: mailshield-ml`)

---

## Project Structure

```text
Spam-Email-Detection/
├── screenshots/
│   ├── home-page.png
│   ├── prediction-spam.png
│   └── prediction-ham.png
├── templates/
│   └── index.html                                       # MailShield HTML/CSS UI
├── Machine_Learning_Based_Spam_Detection_System.ipynb   # Executed beginner-friendly notebook
├── spam_ham_dataset.csv                                 # Enron spam/ham dataset
├── model.pkl                                            # Trained LogisticRegression model
├── vectorizer.pkl                                       # Fitted TfidfVectorizer
├── model_metrics.json                                   # Saved evaluation metrics
├── app.py                                               # Flask web app & JSON API
├── requirements.txt
├── render.yaml                                          # Render blueprint (mailshield-ml)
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
