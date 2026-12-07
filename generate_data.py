"""Génère un jeu de données synthétique au même schéma que le dataset Kaggle
'Stroke Prediction Dataset' (healthcare-dataset-stroke-data.csv).

Si vous avez le vrai CSV Kaggle, placez-le simplement dans data/stroke_data.csv
(il remplace ce fichier) : tout le reste du projet fonctionne à l'identique.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5110

age = np.clip(rng.normal(43, 22, N), 0.5, 82).round(0)
gender = rng.choice(["Male", "Female"], N, p=[0.41, 0.59])
hyp = (rng.random(N) < 1 / (1 + np.exp(-(age - 75) / 9))).astype(int)
heart = (rng.random(N) < 1 / (1 + np.exp(-(age - 82) / 8))).astype(int)
ever_married = np.where((age > 22) & (rng.random(N) < 0.85), "Yes", "No")
work_type = rng.choice(
    ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
    N, p=[0.57, 0.16, 0.13, 0.13, 0.01])
work_type = np.where(age < 16, "children", np.where(work_type == "children", "Private", work_type))
residence = rng.choice(["Urban", "Rural"], N)
glucose = np.clip(rng.gamma(9, 11, N) + (age - 40) * 0.35 + hyp * 12, 55, 272).round(2)
bmi = np.clip(rng.normal(22 + age * 0.12, 6.5, N), 12, 70).round(1)
smoking = rng.choice(["never smoked", "formerly smoked", "smokes", "Unknown"], N,
                     p=[0.37, 0.17, 0.15, 0.31])

logit = (-8.0 + 0.075 * age + 0.9 * hyp + 0.8 * heart
         + 0.008 * (glucose - 100) + 0.25 * (smoking == "smokes")
         + 0.2 * (smoking == "formerly smoked"))
p = 1 / (1 + np.exp(-logit))
stroke = (rng.random(N) < p).astype(int)

df = pd.DataFrame({
    "id": rng.permutation(np.arange(1000, 1000 + N)),
    "gender": gender, "age": age, "hypertension": hyp, "heart_disease": heart,
    "ever_married": ever_married, "work_type": work_type,
    "Residence_type": residence, "avg_glucose_level": glucose, "bmi": bmi,
    "smoking_status": smoking, "stroke": stroke,
})
# valeurs manquantes sur bmi (~4 %), comme dans le dataset réel
df.loc[rng.random(N) < 0.04, "bmi"] = np.nan
df.to_csv("data/stroke_data.csv", index=False)
print(df.shape, "taux d'AVC :", round(df.stroke.mean() * 100, 2), "%")
