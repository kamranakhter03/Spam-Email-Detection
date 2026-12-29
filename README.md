# Spam Email Detection

<p align="justify">An end-to-end <strong>Spam Email Detection</strong> web application built with <strong>Python, Scikit-learn, Flask, HTML, and CSS</strong>. It analyzes email subject lines and message bodies to classify them as <strong>Likely Spam</strong> or <strong>Safe / Genuine</strong> using a leakage-free TF-IDF + tuned Logistic Regression pipeline trained on <strong>4,993 unique emails</strong>. The interface displays clear probability scores, a plain-English safety summary, live message statistics, and the exact words that influenced each prediction.</p>

> **Live Demo:** [https://spam-detect-app.onrender.com](https://spam-detect-app.onrender.com)

---

## Problem Statement

<p align="justify">Unwanted promotional messages and phishing scams waste time and expose users to security risks. Building a reliable spam filter requires more than high overall accuracy — the model must catch as many spam emails as possible (<strong>high Spam Recall</strong>) while minimizing false alarms on genuine personal and work emails (<strong>strong Precision &amp; F1-Score</strong>).</p>

---

## Application Screenshots

### Main Interface (Dark Graphite & Electric Blue UI)
![Spam Email Detection Home](screenshots/home-page.png?v=2)

### Example 1 — Likely Spam Email (`91.5%`)
![Spam Email Detection — Spam Result](screenshots/prediction-spam.png?v=2)

### Example 2 — Safe / Genuine Email (`98.6%`)
![Spam Email Detection — Safe Result](screenshots/prediction-ham.png?v=2)

---

## Key Features

- **Instant Email Classification:** Classifies any email subject and message body as **Likely Spam** or **Safe / Genuine**.
- **Clear Probability Breakdown:** Circular confidence ring plus side-by-side **Chance of Spam** and **Chance of Safe Email** bars.
- **Plain-English Safety Summary:** Dynamic explanation tailored to the prediction and confidence level — no technical jargon for end users.
- **Influential Word Highlights:** Shows the exact spam signal or safe email words that drove the result.
- **Live Text Signals:** Tracks word count, characters, capital letter percentage, and exclamation marks as you type.
- **Quick Test Examples:** One-click sample buttons (**Promo Spam**, **Bank Scam**, **Work Mail**, **Personal**) and instant **Clear** reset.
- **Responsive Dark SaaS UI:** Single-screen desktop layout with clean card balance and mobile-friendly responsiveness.

---

## EDA & Model Evaluation Visualizations

### Exploratory Data Analysis
![Spam Email EDA Overview](screenshots/eda-overview.png?v=2)

### Confusion Matrix & ROC Curve
![Spam Email Model Evaluation](screenshots/model-evaluation.png?v=2)

---

## Dataset, Cleaning & Preprocessing

- **Dataset:** `spam_ham_dataset.csv` (Enron Spam/Ham dataset, included in repository).
- **Data Cleaning:** Removed the `Unnamed: 0` index column and **exact duplicate email records**, leaving **4,993 unique emails**.
- **Stratified Split:** **3,994 training** emails (80%) and **999 unseen test** emails (20%).
- **Text Preprocessing:** Lowercase normalization, leading `subject:` prefix removal, punctuation stripping, and extra whitespace cleanup (`clean_text()`).
- **Zero Data Leakage:** Both `CountVectorizer` and `TfidfVectorizer` were fitted **strictly on training data** inside scikit-learn `Pipeline`s.

---

## Model Comparison (Unseen Test Set — 999 Emails)

| Model | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score (Spam) | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Tuned LogisticRegression (TF-IDF)** | **98.50%** | **96.33%** | **98.63%** | **97.47%** | **0.9981** |
| LogisticRegression + TF-IDF | 98.00% | 94.75% | 98.63% | 96.66% | 0.9969 |
| Tuned MultinomialNB (CountVec) | 96.50% | 91.35% | 97.27% | 94.21% | 0.9860 |
| MultinomialNB + CountVectorizer | 96.00% | 89.41% | 97.95% | 93.49% | 0.9822 |
| MultinomialNB + TF-IDF | 95.90% | 91.72% | 94.54% | 93.11% | 0.9930 |

### Why Tuned LogisticRegression (TF-IDF) Was Selected
- Achieved the **highest overall F1-Score (`97.47%`)**, **Precision (`96.33%`)**, **Recall (`98.63%`)**, **Accuracy (`98.50%`)**, and **ROC-AUC (`0.9981`)**.
- **Test Confusion Matrix:** `[[695, 11], [4, 289]]`
  - **289 / 293** spam emails caught (**only 4 missed**).
  - **695 / 706** safe emails correctly passed (**only 11 false alarms**).

---

## Workflow Architecture

```text
Raw Email Text
  └── clean_text()  (lowercase, remove "subject:", strip punctuation)
        └── TfidfVectorizer  (fit on training data only)
              └── Tuned LogisticRegression
                    └── Spam / Safe Verdict + Probabilities + Key Influential Words
```

---

## Project Structure

```text
Spam-Email-Detection/
├── app.py                                              # Flask backend & /predict API
├── templates/
│   └── index.html                                      # Dark Graphite & Royal Blue web UI
├── screenshots/
│   ├── home-page.png                                   # Main interface screenshot
│   ├── prediction-spam.png                             # Live Spam prediction screenshot
│   ├── prediction-ham.png                              # Live Safe prediction screenshot
│   ├── eda-overview.png                                # EDA visualization
│   └── model-evaluation.png                            # Confusion matrix & ROC curve
├── Machine_Learning_Based_Spam_Detection_System.ipynb  # Complete ML notebook
├── spam_ham_dataset.csv                                # Dataset (Enron Spam/Ham)
├── model.pkl                                           # Trained LogisticRegression model
├── vectorizer.pkl                                      # Fitted TF-IDF vectorizer
├── model_metrics.json                                  # Verified test metrics
├── requirements.txt                                    # Python dependencies
├── render.yaml                                         # Render blueprint (spam-detect-app)
└── README.md
```

---

## Technology Stack

- **Language & ML:** Python, Scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, Joblib
- **Backend:** Flask, Gunicorn
- **Frontend:** Semantic HTML5, Modern CSS3, Vanilla JavaScript
- **Deployment:** Render (`render.yaml` → `spam-detect-app`, Python `3.12.7`)

---

## How to Run Locally

```bash
git clone https://github.com/kamranakhter03/Spam-Email-Detection.git
cd Spam-Email-Detection
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser *(or set `PORT=5001` to run on a different port).*

---

## Author

**Developed By Er. Kamran Akhter**

- Portfolio: [https://kamranakhter03.vercel.app/](https://kamranakhter03.vercel.app/)
- GitHub: [https://github.com/kamranakhter03](https://github.com/kamranakhter03)
- LinkedIn: [https://www.linkedin.com/in/kamranakhter03/](https://www.linkedin.com/in/kamranakhter03/)
