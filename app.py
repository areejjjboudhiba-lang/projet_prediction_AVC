"""Étapes 4 et 5 : API Flask + application web.

Lancer :  python app.py   ->  http://127.0.0.1:5000
Endpoints :
  GET  /          interface web
  GET  /health    état de l'API
  POST /predict   prédiction (JSON)
"""
import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
bundle = joblib.load("model/stroke_model.joblib")
PIPE, FEATURES, THRESH = bundle["pipeline"], bundle["features"], bundle["threshold"]

ALLOWED = {
    "gender": {"Male", "Female"},
    "ever_married": {"Yes", "No"},
    "work_type": {"Private", "Self-employed", "Govt_job", "children", "Never_worked"},
    "Residence_type": {"Urban", "Rural"},
    "smoking_status": {"never smoked", "formerly smoked", "smokes", "Unknown"},
}
RANGES = {"age": (0, 120), "avg_glucose_level": (30, 400), "bmi": (10, 80),
          "hypertension": (0, 1), "heart_disease": (0, 1)}


def validate(data):
    """Retourne (ligne_dataframe, None) ou (None, message_erreur)."""
    if not isinstance(data, dict):
        return None, "Le corps de la requête doit être un objet JSON."
    missing = [f for f in FEATURES if f not in data]
    if missing:
        return None, f"Champs manquants : {', '.join(missing)}"
    row = {}
    for f, (lo, hi) in RANGES.items():
        try:
            v = float(data[f])
        except (TypeError, ValueError):
            return None, f"'{f}' doit être un nombre."
        if not lo <= v <= hi:
            return None, f"'{f}' doit être compris entre {lo} et {hi}."
        row[f] = v
    for f, values in ALLOWED.items():
        if data[f] not in values:
            return None, f"'{f}' doit être l'une des valeurs : {sorted(values)}"
        row[f] = data[f]
    return pd.DataFrame([row])[FEATURES], None


def risk_level(p):
    return "faible" if p < 0.2 else "modéré" if p < 0.5 else "élevé"


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/health")
def health():
    return jsonify(status="ok", model=type(PIPE.named_steps["clf"]).__name__)


@app.post("/predict")
def predict():
    X, err = validate(request.get_json(silent=True))
    if err:
        return jsonify(error=err), 400
    p = float(PIPE.predict_proba(X)[0, 1])
    return jsonify(prediction=int(p >= THRESH), probability=round(p, 4),
                   risk_level=risk_level(p),
                   message="Risque d'AVC détecté" if p >= THRESH else "Pas de risque élevé détecté")


if __name__ == "__main__":
    app.run(debug=True)
