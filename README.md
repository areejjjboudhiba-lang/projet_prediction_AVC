# Prédiction du risque d'AVC (jalta) — Mini-projet Machine Learning

ISI du Kef — L3 — AU 2025-2026

## Structure

```
generate_data.py   génère data/stroke_data.csv (schéma Kaggle "Stroke Prediction")
eda.py             étape 1 : analyse exploratoire (figures/)
train.py           étapes 2-3 : modèle, évaluation, sauvegarde (model/)
app.py             étapes 4-5 : API Flask + application web
templates/index.html   interface web
data/  model/  figures/
```

## Lancer le projet

```bash
pip install -r requirements.txt
python generate_data.py   # inutile si vous mettez le vrai CSV Kaggle dans data/stroke_data.csv
python eda.py
python train.py
python app.py             # puis ouvrir http://127.0.0.1:5000
```

> Pour utiliser le vrai dataset Kaggle, téléchargez `healthcare-dataset-stroke-data.csv`,
> renommez-le `data/stroke_data.csv`, puis relancez `eda.py` et `train.py`.
> (Les 'N/A' de la colonne bmi sont lus comme valeurs manquantes par pandas.)

## Documentation de l'API

### `GET /health`
Réponse : `{"status": "ok", "model": "LogisticRegression"}`

### `POST /predict`
Corps JSON (`Content-Type: application/json`) :

| Champ | Type | Valeurs |
|---|---|---|
| age | nombre | 0 – 120 |
| gender | texte | `Male`, `Female` |
| hypertension | 0/1 | 0 = non, 1 = oui |
| heart_disease | 0/1 | 0 = non, 1 = oui |
| ever_married | texte | `Yes`, `No` |
| work_type | texte | `Private`, `Self-employed`, `Govt_job`, `children`, `Never_worked` |
| Residence_type | texte | `Urban`, `Rural` |
| avg_glucose_level | nombre | 30 – 400 |
| bmi | nombre | 10 – 80 |
| smoking_status | texte | `never smoked`, `formerly smoked`, `smokes`, `Unknown` |

Réponse 200 :
```json
{"prediction": 1, "probability": 0.9805, "risk_level": "élevé", "message": "Risque d'AVC détecté"}
```
`risk_level` : faible (< 0,2), modéré (0,2 – 0,5), élevé (≥ 0,5).

Réponse 400 : `{"error": "message explicatif"}` (champ manquant, valeur hors plage, catégorie inconnue).

### Exemple curl
```bash
curl -X POST http://127.0.0.1:5000/predict -H "Content-Type: application/json" \
  -d '{"age":78,"gender":"Male","hypertension":1,"heart_disease":1,"ever_married":"Yes","work_type":"Private","Residence_type":"Urban","avg_glucose_level":210,"bmi":31,"smoking_status":"smokes"}'
```
