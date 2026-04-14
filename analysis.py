import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from adjustText import adjust_text

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    roc_curve,
    auc,
    classification_report
)


# =============================================================================
# 1. Chargement des données
# =============================================================================

df = pd.read_csv("ibrd_statement_of_loans_and_guarantees_latest_available_snapshot_04-09-2026.csv")


# =============================================================================
# 2. Nettoyage des variables utiles
# =============================================================================

money_cols = [
    "Original Principal Amount (US$)",
    "Cancelled Amount (US$)",
    "Disbursed Amount (US$)",
    "Repaid to IBRD (US$)",
    "Due to IBRD (US$)"
]

for col in money_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Conversion des dates
df["Board Approval Date"] = pd.to_datetime(df["Board Approval Date"], errors="coerce")
df["First Repayment Date"] = pd.to_datetime(df["First Repayment Date"], errors="coerce")
df["Last Repayment Date"] = pd.to_datetime(df["Last Repayment Date"], errors="coerce")

# Année d'approbation
df["Year"] = df["Board Approval Date"].dt.year

# Âge du prêt depuis la date d'approbation
current_date = pd.Timestamp.today().normalize()
df["Loan Age"] = (current_date - df["Board Approval Date"]).dt.days / 365.25

# Durée théorique de remboursement
df["Loan Duration"] = (
    (df["Last Repayment Date"] - df["First Repayment Date"]).dt.days / 365.25
)

# Temps écoulé depuis le début du remboursement
df["Elapsed Repayment Time"] = (
    (current_date - df["First Repayment Date"]).dt.days / 365.25
)

# On borne le temps écoulé
df["Elapsed Repayment Time"] = df["Elapsed Repayment Time"].clip(lower=0)
df["Elapsed Repayment Time"] = np.where(
    df["Loan Duration"].notna(),
    np.minimum(df["Elapsed Repayment Time"], df["Loan Duration"]),
    np.nan
)

# Part théorique du calendrier déjà écoulée
df["Time Ratio"] = df["Elapsed Repayment Time"] / df["LoanDuration"] if "LoanDuration" in df.columns else df["Elapsed Repayment Time"] / df["Loan Duration"]

# Suppression des lignes sans montant principal
df = df.dropna(subset=["Original Principal Amount (US$)"])


# =============================================================================
# 3. Data visualization
# =============================================================================

# --- Distribution des montants de prêts (version log)
plt.figure()
sns.histplot(np.log1p(df["Original Principal Amount (US$)"]), bins=50)
plt.title("Distribution des montants de prêts (log)")
plt.xlabel("log(1 + montant)")
plt.ylabel("Effectif")
plt.tight_layout()
plt.show()

# --- Top 10 pays emprunteurs
top_countries = (
    df.groupby("Country / Economy")["Original Principal Amount (US$)"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure()
top_countries.plot(kind="bar")
plt.title("Top 10 pays emprunteurs")
plt.xlabel("Country / Economy")
plt.ylabel("Montant total (US$)")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# --- Répartition des statuts des prêts
status_counts = df["Loan Status"].value_counts()

plt.figure()
status_counts.plot(kind="bar")
plt.title("Répartition des statuts des prêts")
plt.xlabel("Loan Status")
plt.ylabel("Nombre de prêts")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# --- Évolution des montants prêtés dans le temps
loans_by_year = df.groupby("Year")["Original Principal Amount (US$)"].sum()

plt.figure()
loans_by_year.plot()
plt.title("Évolution des montants prêtés")
plt.xlabel("Année")
plt.ylabel("Montant total (US$)")
plt.tight_layout()
plt.show()


# =============================================================================
# 4. Construction du tableau pays
# =============================================================================

df_country = (
    df.groupby("Country / Economy")
    .agg({
        "Original Principal Amount (US$)": "sum",
        "Cancelled Amount (US$)": "sum",
        "Disbursed Amount (US$)": "sum",
        "Repaid to IBRD (US$)": "sum",
        "Due to IBRD (US$)": "sum",
        "Loan Number": "count",
        "Loan Age": "mean",
        "Time Ratio": "mean"
    })
    .rename(columns={
        "Loan Number": "Number of Loans",
        "Loan Age": "Average Loan Age",
        "Time Ratio": "Average Time Ratio"
    })
)

# Montant net réellement engagé
df_country["Net Principal Amount (US$)"] = (
    df_country["Original Principal Amount (US$)"] -
    df_country["Cancelled Amount (US$)"]
)

# On garde seulement les cas où le montant net est strictement positif
df_country = df_country[df_country["Net Principal Amount (US$)"] > 0]

# Ratio réellement remboursé sur montant net engagé
df_country["repayment_ratio"] = (
    df_country["Repaid to IBRD (US$)"] /
    df_country["Net Principal Amount (US$)"]
)

# Écart entre remboursement réel et remboursement attendu
df_country["Repayment Gap"] = (
    df_country["repayment_ratio"] - df_country["Average Time Ratio"]
)

df_country = df_country.dropna()


# =============================================================================
# 5. ACP sur tous les pays
# =============================================================================

features_pca = df_country[[
    "Net Principal Amount (US$)",
    "Disbursed Amount (US$)",
    "Repaid to IBRD (US$)",
    "Due to IBRD (US$)",
    "Number of Loans",
    "Repayment Gap"
]]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(features_pca)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

loadings = pd.DataFrame(
    pca.components_.T,
    index=features_pca.columns,
    columns=["PC1", "PC2"]
)

print("Variance expliquée par PC1 et PC2 :")
print(pca.explained_variance_ratio_)

print("\nLoadings :")
print(loadings)

# --- Variance expliquée (barplot)
plt.figure()
plt.bar(["PC1", "PC2"], pca.explained_variance_ratio_)
plt.title("Variance expliquée par les deux premières composantes")
plt.ylabel("Variance expliquée")
plt.tight_layout()
plt.show()

# --- Cercle de corrélation
plt.figure(figsize=(6, 6))
texts = []

circle = plt.Circle((0, 0), 1, color="blue", fill=False, linestyle="--")
plt.gca().add_artist(circle)

for i, var in enumerate(features_pca.columns):
    x = loadings.iloc[i, 0]
    y = loadings.iloc[i, 1]

    plt.arrow(0, 0, x, y, head_width=0.03, color="black")

    text = plt.text(
        x * 1.15,
        y * 1.15,
        var,
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.7, edgecolor="none")
    )
    texts.append(text)

adjust_text(texts, arrowprops=dict(arrowstyle="-", color="gray"))

plt.axhline(0, color="grey", linewidth=0.8)
plt.axvline(0, color="grey", linewidth=0.8)
plt.xlim(-1, 1)
plt.ylim(-1, 1)
plt.gca().set_aspect("equal", adjustable="box")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()


# =============================================================================
# 6. ACP sur les principaux pays emprunteurs
# =============================================================================

threshold = df_country["Net Principal Amount (US$)"].quantile(0.90)
big_countries = df_country[df_country["Net Principal Amount (US$)"] > threshold]

features_big = big_countries[[
    "Net Principal Amount (US$)",
    "Disbursed Amount (US$)",
    "Repaid to IBRD (US$)",
    "Due to IBRD (US$)",
    "Number of Loans",
    "Repayment Gap"
]]

scaler_big = StandardScaler()
X_big_scaled = scaler_big.fit_transform(features_big)

pca_big = PCA(n_components=2)
X_big_pca = pca_big.fit_transform(X_big_scaled)

plt.figure()
plt.scatter(X_big_pca[:, 0], X_big_pca[:, 1])

for i, country in enumerate(features_big.index):
    plt.text(X_big_pca[i, 0], X_big_pca[i, 1], country, fontsize=9)

plt.title("ACP des principaux pays emprunteurs")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()


# =============================================================================
# Variance expliquée et variance cumulée de l'ACP
# =============================================================================

pca_full = PCA()
pca_full.fit(X_scaled)

explained_variance = pca_full.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

components = np.arange(1, len(explained_variance) + 1)

plt.figure()
plt.bar(components, explained_variance, alpha=0.7, label="Variance expliquée")
plt.step(
    components,
    cumulative_variance,
    where="mid",
    color="red",
    label="Variance cumulée"
)

plt.title("Variance expliquée et cumulée par composante")
plt.xlabel("Composantes principales")
plt.ylabel("Proportion de variance expliquée")
plt.xticks(components)
plt.ylim(0, 1.05)
plt.legend()
plt.tight_layout()
plt.show()


# =============================================================================
# 7. Clustering
# =============================================================================

inertia = []
k_values = range(1, 10)

for k in k_values:
    kmeans = KMeans(n_clusters=k, random_state=0)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

plt.figure()
plt.plot(k_values, inertia, marker="o")
plt.title("Méthode du coude")
plt.xlabel("Nombre de clusters")
plt.ylabel("Inertie")
plt.tight_layout()
plt.show()

# Choix de k = 3
kmeans = KMeans(n_clusters=3, random_state=0)
clusters = kmeans.fit_predict(X_scaled)

df_country["cluster"] = clusters

plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters)
plt.title("Clusters des pays (ACP)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.show()

cluster_analysis = df_country.groupby("cluster").mean()
print("\nAnalyse moyenne par cluster :")
print(cluster_analysis)


# =============================================================================
# 8. Apprentissage supervisé
# =============================================================================

# Variable cible basée sur le retard de remboursement
df_country["risk"] = (df_country["Repayment Gap"] < -0.15).astype(int)

# Variables explicatives / cible
# Version corrigée pour limiter le data leakage
X_supervised = df_country[[
    "Disbursed Amount (US$)",
    "Number of Loans",
    "Average Loan Age"
]]

y = df_country["risk"]

# Séparation apprentissage / test
X_train, X_test, y_train, y_test = train_test_split(
    X_supervised, y, test_size=0.2, random_state=0
)

# --- Arbre de décision
tree = DecisionTreeClassifier(max_depth=3, random_state=0)
tree.fit(X_train, y_train)

y_pred_tree = tree.predict(X_test)
acc_tree = accuracy_score(y_test, y_pred_tree)
print("\nAccuracy arbre :", acc_tree)

# --- Forêt aléatoire
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=0,
    class_weight="balanced"
)
rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
print("Accuracy RF :", acc_rf)

# --- Importance des variables
importances = pd.Series(rf.feature_importances_, index=X_supervised.columns)
print("\nImportance des variables :")
print(importances.sort_values(ascending=False))

# --- Score out-of-bag
rf_oob = RandomForestClassifier(
    n_estimators=100,
    oob_score=True,
    bootstrap=True,
    random_state=0,
    class_weight="balanced"
)
rf_oob.fit(X_train, y_train)
print("\nOOB score :", rf_oob.oob_score_)

# --- Validation croisée
cv_scores = cross_val_score(rf, X_supervised, y, cv=5)
print("\nScores de validation croisée RF :", cv_scores)
print("Score moyen CV RF :", cv_scores.mean())

# --- Rapport de classification
print("\nRapport de classification RF :")
print(classification_report(
    y_test,
    y_pred_rf,
    target_names=["Faible risque", "Risque élevé"]
))

# --- KNN
scaler_knn = StandardScaler()
X_supervised_scaled = scaler_knn.fit_transform(X_supervised)

X_train_knn, X_test_knn, y_train_knn, y_test_knn = train_test_split(
    X_supervised_scaled, y, test_size=0.2, random_state=0
)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_knn, y_train_knn)

y_pred_knn = knn.predict(X_test_knn)
acc_knn = accuracy_score(y_test_knn, y_pred_knn)
print("Accuracy KNN :", acc_knn)

# --- Matrice de confusion
cm = confusion_matrix(y_test, y_pred_rf)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Matrice de confusion - Random Forest")
plt.xlabel("Prédictions")
plt.ylabel("Réel")
plt.xticks([0.5, 1.5], ["Faible risque", "Risque élevé"])
plt.yticks([0.5, 1.5], ["Faible risque", "Risque élevé"])
plt.tight_layout()
plt.show()

# --- Importance des variables
importances_sorted = importances.sort_values(ascending=True)

plt.figure()
ax = importances_sorted.plot(kind="barh")
plt.title("Importance des variables - Random Forest")
plt.xlabel("Importance")
plt.ylabel("Variables")

for i, v in enumerate(importances_sorted.values):
    ax.text(v + 0.005, i, f"{v:.3f}", va="center")

plt.tight_layout()
plt.show()

# --- Courbe ROC
y_proba = rf.predict_proba(X_test)[:, 1]

fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0, 1], [0, 1], linestyle="--")
plt.title("Courbe ROC - Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.tight_layout()
plt.show()

# --- Validation croisée
plt.figure()
sns.boxplot(y=cv_scores)

mean_score = cv_scores.mean()
plt.axhline(mean_score, linestyle="--", label=f"Moyenne = {mean_score:.2f}")

plt.title("Validation croisée - Random Forest")
plt.ylabel("Accuracy")
plt.legend()
plt.tight_layout()
plt.show()

# --- Comparaison des modèles
model_scores = {
    "Decision Tree": acc_tree,
    "Random Forest": acc_rf,
    "KNN": acc_knn
}

plt.figure()
plt.bar(model_scores.keys(), model_scores.values())
plt.title("Comparaison des modèles")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

for i, v in enumerate(model_scores.values()):
    plt.text(i, v + 0.01, f"{v:.2f}", ha="center")

plt.tight_layout()
plt.show()