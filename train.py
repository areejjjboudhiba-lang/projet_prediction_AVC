"""Étapes 2 et 3 : construction, évaluation et sauvegarde du modèle."""
import json
import joblib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, roc_auc_score, mean_absolute_error,
                             mean_squared_error, classification_report)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

sns.set_theme(style="whitegrid")
RS = 42

df = pd.read_csv("data/stroke_data.csv").drop(columns="id")
NUM = ["age", "avg_glucose_level", "bmi"]
BIN = ["hypertension", "heart_disease"]
CAT = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
FEATURES = NUM + BIN + CAT
X, y = df[FEATURES], df["stroke"]

# --- Séparation apprentissage / test (stratifiée : la classe AVC est rare) ---
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
    ("bin", "passthrough", BIN),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT),
])

candidates = {
    "Régression logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "KNN (k=15)": KNeighborsClassifier(n_neighbors=15),
    "Arbre de décision": DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=RS),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, min_samples_leaf=5,
                                            class_weight="balanced", random_state=RS, n_jobs=-1),
}

# --- Comparaison par validation croisée (ROC-AUC) sur l'apprentissage uniquement ---
cv = StratifiedKFold(5, shuffle=True, random_state=RS)
rows = []
for name, clf in candidates.items():
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    s = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="roc_auc")
    rows.append({"Modèle": name, "ROC-AUC (CV 5 plis)": round(s.mean(), 3), "écart-type": round(s.std(), 3)})
cmp_df = pd.DataFrame(rows).sort_values("ROC-AUC (CV 5 plis)", ascending=False)
print(cmp_df.to_string(index=False))
cmp_df.to_csv("model/comparaison_modeles.csv", index=False)

best_name = cmp_df.iloc[0]["Modèle"]
print("\nModèle retenu :", best_name)
model = Pipeline([("pre", pre), ("clf", candidates[best_name])]).fit(X_tr, y_tr)

# --- Évaluation sur le jeu de test ---
proba = model.predict_proba(X_te)[:, 1]
THRESH = 0.5
pred = (proba >= THRESH).astype(int)

metrics = {
    "modele": best_name,
    "seuil": THRESH,
    "exactitude": accuracy_score(y_te, pred),
    "precision": precision_score(y_te, pred, zero_division=0),
    "rappel": recall_score(y_te, pred),
    "f1": f1_score(y_te, pred),
    "roc_auc": roc_auc_score(y_te, proba),
    # métriques "régression" appliquées aux probabilités (demandées par le sujet pour le résiduel)
    "MAE": mean_absolute_error(y_te, proba),
    "MSE": mean_squared_error(y_te, proba),
    "RMSE": float(np.sqrt(mean_squared_error(y_te, proba))),
    "matrice_confusion": confusion_matrix(y_te, pred).tolist(),
}
print(json.dumps(metrics, indent=2))
print(classification_report(y_te, pred, target_names=["Pas d'AVC", "AVC"]))
json.dump(metrics, open("model/metrics.json", "w"), indent=2)

# --- Figures ---
plt.figure(figsize=(4.8, 4))
sns.heatmap(confusion_matrix(y_te, pred), annot=True, fmt="d", cmap="Blues",
            xticklabels=["Pas d'AVC", "AVC"], yticklabels=["Pas d'AVC", "AVC"])
plt.xlabel("Prédit"); plt.ylabel("Réel"); plt.title("Matrice de confusion (test)")
plt.tight_layout(); plt.savefig("figures/06_confusion.png", dpi=150); plt.close()

resid = y_te.values - proba
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.scatterplot(x=proba, y=resid, hue=y_te.values, palette={0: "#6baed6", 1: "#d62728"},
                alpha=0.6, s=18, ax=ax[0])
ax[0].axhline(0, color="k", lw=1)
ax[0].set(xlabel="Probabilité prédite d'AVC", ylabel="Résidu (réel − probabilité)",
          title="Graphique résiduel")
ax[0].legend(title="AVC réel")
sns.histplot(resid, bins=40, kde=True, ax=ax[1], color="#3182bd")
ax[1].set(xlabel="Résidu", title="Distribution des résidus")
plt.tight_layout(); plt.savefig("figures/07_residus.png", dpi=150); plt.close()

# Importance des variables (si disponible)
clf = model.named_steps["clf"]
names = model.named_steps["pre"].get_feature_names_out()
if hasattr(clf, "feature_importances_"):
    imp = pd.Series(clf.feature_importances_, index=names).sort_values(ascending=False).head(12)
elif hasattr(clf, "coef_"):
    imp = pd.Series(clf.coef_[0], index=names).sort_values(key=abs, ascending=False).head(12)
else:
    imp = None
if imp is not None:
    plt.figure(figsize=(7, 5))
    imp.iloc[::-1].plot.barh(color="#3182bd")
    plt.title("Variables les plus influentes"); plt.tight_layout()
    plt.savefig("figures/08_importance.png", dpi=150); plt.close()
    print("\nParamètres / importances :\n", imp.round(3))

# --- Sauvegarde ---
joblib.dump({"pipeline": model, "features": FEATURES, "threshold": THRESH}, "model/stroke_model.joblib")
print("\nModèle sauvegardé : model/stroke_model.joblib")
