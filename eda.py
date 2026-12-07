"""Étape 1 : analyse exploratoire (Seaborn). Les figures vont dans figures/."""
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sns.set_theme(style="whitegrid")
df = pd.read_csv("data/stroke_data.csv")

print("Dimensions :", df.shape)
print("\nTypes :\n", df.dtypes)
print("\nValeurs manquantes :\n", df.isna().sum())
print("\nStatistiques :\n", df.describe().round(2))
print("\nDistribution de la cible :\n", df.stroke.value_counts(normalize=True).round(4))

# 1. Distribution de la cible
plt.figure(figsize=(4.5, 4))
sns.countplot(x="stroke", data=df, palette="Set2", hue="stroke", legend=False)
plt.title("Distribution de la variable cible (AVC)")
plt.tight_layout(); plt.savefig("figures/01_cible.png", dpi=150); plt.close()

# 2. Variables numériques selon la cible
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, c in zip(ax, ["age", "avg_glucose_level", "bmi"]):
    sns.boxplot(x="stroke", y=c, data=df, ax=a, palette="Set2", hue="stroke", legend=False)
    a.set_title(f"{c} selon AVC")
plt.tight_layout(); plt.savefig("figures/02_numeriques.png", dpi=150); plt.close()

# 3. Variables catégorielles : taux d'AVC
cats = ["gender", "hypertension", "heart_disease", "ever_married",
        "work_type", "Residence_type", "smoking_status"]
fig, ax = plt.subplots(2, 4, figsize=(18, 8))
for a, c in zip(ax.ravel(), cats):
    sns.barplot(x=c, y="stroke", data=df, ax=a, errorbar=None, palette="viridis", hue=c, legend=False)
    a.set_title(f"Taux d'AVC par {c}")
    a.tick_params(axis="x", rotation=25)
    a.set_ylabel("taux d'AVC")
ax.ravel()[-1].axis("off")
plt.tight_layout(); plt.savefig("figures/03_categorielles.png", dpi=150); plt.close()

# 4. Matrice de corrélation
num = df.drop(columns="id").select_dtypes("number")
plt.figure(figsize=(7, 5.5))
sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matrice de corrélation")
plt.tight_layout(); plt.savefig("figures/04_correlation.png", dpi=150); plt.close()

# 5. Age vs glucose
plt.figure(figsize=(7, 5))
sns.scatterplot(x="age", y="avg_glucose_level", hue="stroke", data=df,
                palette={0: "#9ecae1", 1: "#d62728"}, alpha=0.6, s=18)
plt.title("Âge vs glycémie moyenne")
plt.tight_layout(); plt.savefig("figures/05_age_glucose.png", dpi=150); plt.close()

print("\nCorrélation avec stroke :\n", num.corr()["stroke"].sort_values(ascending=False).round(3))
