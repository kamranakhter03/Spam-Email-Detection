import os
import re

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
VEC_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)
FEATURE_NAMES = vectorizer.get_feature_names_out()


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"^\s*subject\s*:", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_top_keywords(vec_row, is_spam: bool, limit: int = 6):
    """Return top words present in this email that influenced the prediction."""
    indices = vec_row.indices
    if len(indices) == 0:
        return []

    if hasattr(model, "coef_"):
        weights = model.coef_[0]
        scored = [(FEATURE_NAMES[i], float(weights[i] * vec_row[0, i])) for i in indices]
        scored.sort(key=lambda item: item[1], reverse=is_spam)
        filtered = [w for w, s in scored if (s > 0 if is_spam else s < 0)]
        return filtered[:limit]

    if hasattr(model, "feature_log_prob_"):
        diff = model.feature_log_prob_[1] - model.feature_log_prob_[0]
        scored = [(FEATURE_NAMES[i], float(diff[i])) for i in indices]
        scored.sort(key=lambda item: item[1], reverse=is_spam)
        filtered = [w for w, s in scored if (s > 0 if is_spam else s < 0)]
        return filtered[:limit]

    return []


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "model_loaded": True})


@app.route("/predict", methods=["POST"])
def predict():
    try:
        if request.is_json:
            email_text = (request.get_json(silent=True) or {}).get("email", "")
        else:
            email_text = request.form.get("email", "")

        if not str(email_text).strip():
            return jsonify({"status": "error", "message": "Please enter email text to analyze."}), 400

        cleaned = clean_text(email_text)
        if not cleaned:
            return jsonify({"status": "error", "message": "Please include readable words in the email text."}), 400

        email_vec = vectorizer.transform([cleaned])
        probs = model.predict_proba(email_vec)[0]
        ham_prob = float(probs[0])
        spam_prob = float(probs[1])
        pred = int(model.predict(email_vec)[0])
        is_spam = pred == 1

        return jsonify({
            "status": "success",
            "prediction": "Spam" if is_spam else "Not Spam",
            "confidence": round(max(ham_prob, spam_prob), 4),
            "spam_probability": round(spam_prob * 100, 2),
            "ham_probability": round(ham_prob * 100, 2),
            "word_count": len(cleaned.split()),
            "keywords": get_top_keywords(email_vec, is_spam=is_spam),
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": f"Prediction failed: {exc}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG", "0") == "1")
