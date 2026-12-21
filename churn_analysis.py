# Customer Churn Prediction - Data Science Project
# Student: Jebran Shafiq
# Lovely Professional University


# Import Libraries
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)


# Global plot style
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "#f8f9fa",
        "axes.grid": True,
        "grid.alpha": 0.4,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
PALETTE = ["#2ecc71", "#e74c3c"]
import os
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "figures") + os.sep

os.makedirs(OUT, exist_ok=True)

# Load Dataset
print("=" * 60)
print("CUSTOMER CHURN PREDICTION - DATA SCIENCE PROJECT")
print("=" * 60)

df = pd.read_csv(os.path.join(BASE, "data", "telco_churn.csv"))

print(f"\n[INFO] Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
print("\n[HEAD]\n", df.head())
print("\n[DTYPES]\n", df.dtypes)
print("\n[DESCRIBE]\n", df.describe())

# Data Cleaning
print("\n--- DATA CLEANING ---")

# TotalCharges is object dtype due to blank strings — convert to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

# Check for missing values
print(f"Missing values before cleaning:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

# Drop rows with missing TotalCharges (only 11 rows — new customers with tenure=0)
df.dropna(subset=["TotalCharges"], inplace=True)

# Ignore customer ID if present in a fresh download
df.drop("customerID", axis=1, errors="ignore", inplace=True)

# Convert SeniorCitizen to readable labels
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

print(f"Dataset after cleaning: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Churn distribution:\n{df['Churn'].value_counts()}")
print(f"Churn rate: {df['Churn'].value_counts(normalize=True)['Yes'] * 100:.1f}%")

#
# SECTION 4: FIGURE 1 — CHURN DISTRIBUTION (PIE + BAR)
#
churn_counts = df["Churn"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Customer Churn Distribution", fontsize=16, fontweight="bold", y=1.02)

# Pie chart
axes[0].pie(
    churn_counts,
    labels=["No Churn", "Churned"],
    colors=["#2ecc71", "#e74c3c"],
    autopct="%1.1f%%",
    startangle=90,
    wedgeprops={"edgecolor": "white", "linewidth": 2},
    textprops={"fontsize": 12},
)
axes[0].set_title("Churn Proportion", fontsize=13, fontweight="bold")

# Bar chart
bars = axes[1].bar(
    ["No Churn", "Churned"],
    churn_counts.values,
    color=["#2ecc71", "#e74c3c"],
    edgecolor="white",
    linewidth=1.5,
    width=0.5,
)
for bar, val in zip(bars, churn_counts.values):
    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 50,
        f"{val:,}",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )
axes[1].set_title("Churn Count", fontsize=13, fontweight="bold")
axes[1].set_ylabel("Number of Customers", fontsize=11)
axes[1].set_ylim(0, churn_counts.max() * 1.15)

plt.tight_layout()
plt.savefig(f"{OUT}fig1_churn_distribution.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig1_churn_distribution.png")

# SECTION 5: FIGURE 2 — TENURE HISTOGRAM
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Customer Tenure Analysis", fontsize=16, fontweight="bold")

# Overall tenure
axes[0].hist(df["tenure"], bins=30, color="#3498db", edgecolor="white", linewidth=0.8)
axes[0].set_title("Distribution of Customer Tenure", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Tenure (Months)", fontsize=11)
axes[0].set_ylabel("Number of Customers", fontsize=11)
axes[0].axvline(
    df["tenure"].mean(),
    color="#e74c3c",
    linestyle="--",
    linewidth=2,
    label=f"Mean: {df['tenure'].mean():.1f} mo",
)
axes[0].legend(fontsize=10)

# Tenure by churn
for label, color in zip(["No", "Yes"], ["#2ecc71", "#e74c3c"]):
    subset = df[df["Churn"] == label]["tenure"]
    axes[1].hist(
        subset,
        bins=25,
        alpha=0.7,
        color=color,
        edgecolor="white",
        label=label,
        linewidth=0.8,
    )
axes[1].set_title("Tenure: Churn vs No Churn", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Tenure (Months)", fontsize=11)
axes[1].set_ylabel("Number of Customers", fontsize=11)
axes[1].legend(title="Churned", fontsize=10)

plt.tight_layout()
plt.savefig(f"{OUT}fig2_tenure_histogram.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig2_tenure_histogram.png")

# SECTION 6: FIGURE 3 — BOX PLOTS (Monthly & Total Charges)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle("Charges Analysis by Churn Status", fontsize=16, fontweight="bold")

sns.boxplot(
    data=df, x="Churn", y="MonthlyCharges", hue="Churn", legend=False, palette=PALETTE, ax=axes[0], linewidth=1.5
)
axes[0].set_title("Monthly Charges by Churn", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Churn", fontsize=11)
axes[0].set_ylabel("Monthly Charges ($)", fontsize=11)

sns.boxplot(
    data=df, x="Churn", y="TotalCharges", hue="Churn", legend=False, palette=PALETTE, ax=axes[1], linewidth=1.5
)
axes[1].set_title("Total Charges by Churn", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Churn", fontsize=11)
axes[1].set_ylabel("Total Charges ($)", fontsize=11)

plt.tight_layout()
plt.savefig(f"{OUT}fig3_boxplots_charges.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig3_boxplots_charges.png")

# SECTION 7: FIGURE 4 — SCATTER PLOT (Tenure vs Monthly Charges)
fig, ax = plt.subplots(figsize=(10, 6))
colors = df["Churn"].map({"No": "#2ecc71", "Yes": "#e74c3c"})
scatter = ax.scatter(
    df["tenure"], df["MonthlyCharges"], c=colors, alpha=0.4, s=20, edgecolors="none"
)
ax.set_title(
    "Tenure vs Monthly Charges (by Churn Status)", fontsize=14, fontweight="bold"
)
ax.set_xlabel("Tenure (Months)", fontsize=12)
ax.set_ylabel("Monthly Charges ($)", fontsize=12)
legend_elements = [
    mpatches.Patch(color="#2ecc71", label="No Churn"),
    mpatches.Patch(color="#e74c3c", label="Churned"),
]
ax.legend(handles=legend_elements, fontsize=11)
plt.tight_layout()
plt.savefig(f"{OUT}fig4_scatter_tenure_charges.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig4_scatter_tenure_charges.png")

# SECTION 8: FIGURE 5 — CONTRACT TYPE & INTERNET SERVICE (Bar Charts)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Churn by Service & Contract Type", fontsize=16, fontweight="bold")

# Contract type
contract_churn = df.groupby(["Contract", "Churn"]).size().unstack()
contract_churn.plot(
    kind="bar",
    ax=axes[0],
    color=PALETTE,
    edgecolor="white",
    linewidth=1,
    rot=0,
    width=0.6,
)
axes[0].set_title("Contract Type vs Churn", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Contract Type", fontsize=11)
axes[0].set_ylabel("Number of Customers", fontsize=11)
axes[0].legend(title="Churned", labels=["No", "Yes"], fontsize=10)
for container in axes[0].containers:
    axes[0].bar_label(container, fontsize=9, padding=2)

# Internet service
internet_churn = df.groupby(["InternetService", "Churn"]).size().unstack()
internet_churn.plot(
    kind="bar",
    ax=axes[1],
    color=PALETTE,
    edgecolor="white",
    linewidth=1,
    rot=0,
    width=0.6,
)
axes[1].set_title("Internet Service vs Churn", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Internet Service Type", fontsize=11)
axes[1].set_ylabel("Number of Customers", fontsize=11)
axes[1].legend(title="Churned", labels=["No", "Yes"], fontsize=10)
for container in axes[1].containers:
    axes[1].bar_label(container, fontsize=9, padding=2)

plt.tight_layout()
plt.savefig(f"{OUT}fig5_contract_internet_churn.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig5_contract_internet_churn.png")

# SECTION 9: FIGURE 6 — CORRELATION HEATMAP
# Encode binary columns for correlation
df_corr = df.copy()
binary_cols = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn",
    "SeniorCitizen",
]
le = LabelEncoder()
for col in binary_cols:
    df_corr[col] = le.fit_transform(df_corr[col])

num_df = df_corr[
    [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "Churn",
    ]
]
corr_matrix = num_df.corr()

fig, ax = plt.subplots(figsize=(9, 7))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    mask=mask,
    ax=ax,
    linewidths=0.5,
    linecolor="white",
    annot_kws={"size": 11},
    vmin=-1,
    vmax=1,
    cbar_kws={"shrink": 0.8},
)
ax.set_title("Correlation Heatmap of Key Features", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUT}fig6_correlation_heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig6_correlation_heatmap.png")

# SECTION 10: FIGURE 7 — PAIRPLOT
pairplot_df = df_corr[["tenure", "MonthlyCharges", "TotalCharges", "Churn"]].copy()
pairplot_df["Churn_Label"] = pairplot_df["Churn"].map({0: "No Churn", 1: "Churned"})
g = sns.pairplot(
    pairplot_df,
    hue="Churn_Label",
    vars=["tenure", "MonthlyCharges", "TotalCharges"],
    palette={"No Churn": "#2ecc71", "Churned": "#e74c3c"},
    diag_kind="hist",
    plot_kws={"alpha": 0.4, "s": 15},
    diag_kws={"alpha": 0.6},
)
g.figure.suptitle(
    "Pairplot of Numerical Features by Churn", y=1.02, fontsize=14, fontweight="bold"
)
g.figure.savefig(f"{OUT}fig7_pairplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig7_pairplot.png")

# SECTION 11: FIGURE 8 — ADDITIONAL INSIGHTS (Senior Citizen, Payment Method)
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Additional Churn Insights", fontsize=16, fontweight="bold")

# Senior Citizen churn rate
senior = df.groupby("SeniorCitizen")["Churn"].apply(
    lambda x: (x == "Yes").sum() / len(x) * 100
)
colors_sc = ["#3498db", "#e67e22"]
bars = axes[0].bar(
    senior.index,
    senior.values,
    color=colors_sc,
    edgecolor="white",
    linewidth=1.5,
    width=0.4,
)
for bar, val in zip(bars, senior.values):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{val:.1f}%",
        ha="center",
        va="bottom",
        fontsize=12,
        fontweight="bold",
    )
axes[0].set_title("Churn Rate: Senior vs Non-Senior", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Senior Citizen", fontsize=11)
axes[0].set_ylabel("Churn Rate (%)", fontsize=11)
axes[0].set_ylim(0, senior.max() * 1.2)

# Payment method churn rate
payment_churn = (
    df.groupby("PaymentMethod")["Churn"]
    .apply(lambda x: (x == "Yes").sum() / len(x) * 100)
    .sort_values(ascending=True)
)
colors_pm = ["#27ae60", "#2980b9", "#8e44ad", "#e74c3c"]
bars2 = axes[1].barh(
    payment_churn.index,
    payment_churn.values,
    color=colors_pm,
    edgecolor="white",
    linewidth=1,
)
for bar, val in zip(bars2, payment_churn.values):
    axes[1].text(
        val + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.1f}%",
        va="center",
        fontsize=10,
        fontweight="bold",
    )
axes[1].set_title("Churn Rate by Payment Method", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Churn Rate (%)", fontsize=11)
axes[1].set_xlim(0, payment_churn.max() * 1.25)

plt.tight_layout()
plt.savefig(f"{OUT}fig8_senior_payment_churn.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig8_senior_payment_churn.png")

# Logistic Regression Model
print("\nLogistic Regression Model")

data = df.copy()

# Convert text columns into numbers
cat_cols = data.select_dtypes(include="object").columns
for col in cat_cols:
    data[col] = LabelEncoder().fit_transform(data[col])

X = data.drop("Churn", axis=1)
y = data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_sc, y_train)
y_pred = model.predict(X_test_sc)

acc = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churned"]))

# Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 5))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm, display_labels=["No Churn", "Churned"]
)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(
    f"Confusion Matrix — Logistic Regression\nAccuracy: {acc * 100:.2f}%",
    fontsize=13,
    fontweight="bold",
)
plt.tight_layout()
plt.savefig(f"{OUT}fig9_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()
print("Confusion Matrix Saved")


# Feature Importance

feature_importance = (
    pd.DataFrame({"Feature": X.columns, "Coefficient": np.abs(model.coef_[0])})
    .sort_values("Coefficient", ascending=True)
    .tail(10)
)

fig, ax = plt.subplots(figsize=(9, 6))
colors_fi = [
    "#e74c3c" if c > feature_importance["Coefficient"].median() else "#3498db"
    for c in feature_importance["Coefficient"]
]
bars = ax.barh(
    feature_importance["Feature"],
    feature_importance["Coefficient"],
    color=colors_fi,
    edgecolor="white",
    linewidth=1,
)
for bar, val in zip(bars, feature_importance["Coefficient"]):
    ax.text(
        val + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.3f}",
        va="center",
        fontsize=9,
    )
ax.set_title(
    "Top 10 Most Important Features (Logistic Regression)",
    fontsize=13,
    fontweight="bold",
)
plt.savefig(f"{OUT}fig10_feature_importance.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig10_feature_importance.png")

# PRINT FINAL SUMMARY
print("\n" + "=" * 60)
print("PROJECT SUMMARY")
print("=" * 60)
print(f"Total Customers Analyzed : {len(df):,}")
print(f"Churn Rate               : {(df['Churn'] == 'Yes').mean() * 100:.1f}%")
print(
    f"Avg Tenure (No Churn)    : {df[df['Churn'] == 'No']['tenure'].mean():.1f} months"
)
print(
    f"Avg Tenure (Churned)     : {df[df['Churn'] == 'Yes']['tenure'].mean():.1f} months"
)
print(
    f"Avg Monthly Charges (No) : ${df[df['Churn'] == 'No']['MonthlyCharges'].mean():.2f}"
)
print(
    f"Avg Monthly Charges (Yes): ${df[df['Churn'] == 'Yes']['MonthlyCharges'].mean():.2f}"
)
print(f"Model Accuracy           : {acc * 100:.2f}%")
print("\n[DONE] All 10 figures saved to figures/")

# Save accuracy for report
import json

stats = {
    "total_customers": len(df),
    "churn_rate": round((df["Churn"] == "Yes").mean() * 100, 1),
    "accuracy": round(acc * 100, 2),
    "avg_tenure_no": round(df[df["Churn"] == "No"]["tenure"].mean(), 1),
    "avg_tenure_yes": round(df[df["Churn"] == "Yes"]["tenure"].mean(), 1),
    "avg_mc_no": round(df[df["Churn"] == "No"]["MonthlyCharges"].mean(), 2),
    "avg_mc_yes": round(df[df["Churn"] == "Yes"]["MonthlyCharges"].mean(), 2),
}



# Re-load clean splits (already computed above, recreate for clarity)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

# Reuse data, X, y, scaler from above (already in scope)
# But re-split cleanly
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
sc2 = StandardScaler()
X_tr_sc = sc2.fit_transform(X_tr)
X_te_sc = sc2.transform(X_te)

# K-Means Clustering
print("\n--- K-MEANS CLUSTERING ---")

# Use tenure and MonthlyCharges for clustering (interpretable 2D)
cluster_features = df[["tenure", "MonthlyCharges"]].copy()
cluster_scaled = StandardScaler().fit_transform(cluster_features)

inertias = []
K_range = range(1, 11)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(cluster_scaled)
    inertias.append(km.inertia_)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
fig.suptitle(
    "K-Means Clustering — Customer Segmentation", fontsize=16, fontweight="bold"
)

# Elbow curve
axes[0].plot(
    list(K_range),
    inertias,
    "o-",
    color="#2980b9",
    linewidth=2.5,
    markersize=8,
    markerfacecolor="#e74c3c",
    markeredgecolor="white",
    markeredgewidth=1.5,
)
axes[0].axvline(x=3, color="#e74c3c", linestyle="--", linewidth=2, label="Optimal K=3")
axes[0].set_title("Elbow Method — Finding Optimal K", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Number of Clusters (K)", fontsize=11)
axes[0].set_ylabel("Inertia (Within-Cluster Sum of Squares)", fontsize=11)
axes[0].legend(fontsize=10)
axes[0].set_xticks(list(K_range))

# Create 3 customer groups
km_final = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = km_final.fit_predict(cluster_scaled)
# K-means cluster IDs are arbitrary. Order them by mean tenure for consistent labels.
order = np.argsort(km_final.cluster_centers_[:, 0])
labels = np.argsort(order)[labels]
df["Cluster"] = labels

cluster_colors = ["#3498db", "#2ecc71", "#e74c3c"]
cluster_names = ["Short tenure", "Mid tenure", "Long tenure"]
for cid, (col, name) in enumerate(zip(cluster_colors, cluster_names)):
    mask = df["Cluster"] == cid
    axes[1].scatter(
        df.loc[mask, "tenure"],
        df.loc[mask, "MonthlyCharges"],
        c=col,
        alpha=0.5,
        s=18,
        label=name,
        edgecolors="none",
    )

# Use original scale centroids
orig_sc = StandardScaler().fit(cluster_features)
centers_orig = orig_sc.inverse_transform(km_final.cluster_centers_[order])
axes[1].scatter(
    centers_orig[:, 0],
    centers_orig[:, 1],
    c="black",
    s=180,
    marker="X",
    zorder=5,
    label="Centroids",
    edgecolors="white",
    linewidth=1.5,
)
axes[1].set_title(
    "K-Means Clusters (K=3) — Tenure vs Monthly Charges", fontsize=13, fontweight="bold"
)
axes[1].set_xlabel("Tenure (Months)", fontsize=11)
axes[1].set_ylabel("Monthly Charges ($)", fontsize=11)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUT}fig11_kmeans_clustering.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig11_kmeans_clustering.png")

# Cluster stats
print("\nCluster Statistics:")
for cid, name in enumerate(cluster_names):
    mask = df["Cluster"] == cid
    churn_r = (df.loc[mask, "Churn"] == "Yes").mean() * 100
    print(
        f"  Cluster {cid} ({name}): {mask.sum()} customers, "
        f"Avg Tenure={df.loc[mask, 'tenure'].mean():.1f} mo, "
        f"Avg Charge=${df.loc[mask, 'MonthlyCharges'].mean():.2f}, "
        f"Churn={churn_r:.1f}%"
    )


# Cluster Churn Rate

cluster_churn = []
for cid, name in enumerate(cluster_names):
    mask = df["Cluster"] == cid
    rate = (df.loc[mask, "Churn"] == "Yes").mean() * 100
    cluster_churn.append((name, rate, mask.sum()))

fig, ax = plt.subplots(figsize=(9, 5))
names_c = [x[0] for x in cluster_churn]
rates_c = [x[1] for x in cluster_churn]
sizes_c = [x[2] for x in cluster_churn]
bars = ax.bar(
    names_c, rates_c, color=cluster_colors, edgecolor="white", linewidth=1.5, width=0.5
)
for bar, rate, sz in zip(bars, rates_c, sizes_c):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.5,
        f"{rate:.1f}%\n(n={sz:,})",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold",
    )
ax.set_title(
    "Churn Rate by Customer Segment (K-Means Clusters)", fontsize=14, fontweight="bold"
)
ax.set_xlabel("Customer Segment", fontsize=12)
ax.set_ylabel("Churn Rate (%)", fontsize=12)
ax.set_ylim(0, max(rates_c) * 1.25)
plt.tight_layout()
plt.savefig(f"{OUT}fig12_cluster_churn_rate.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig12_cluster_churn_rate.png")

# TRAIN KNN + DECISION TREE, COMPARE ALL 3 MODELS
print("\n--- MODEL COMPARISON ---")

models = {
    "Logistic\nRegression": LogisticRegression(max_iter=1000, random_state=42),
    "K-Nearest\nNeighbors": KNeighborsClassifier(n_neighbors=7),
    "Decision\nTree": DecisionTreeClassifier(max_depth=6, random_state=42),
}

results = {}
for name, mdl in models.items():
    mdl.fit(X_tr_sc, y_tr)
    preds = mdl.predict(X_te_sc)
    acc = accuracy_score(y_te, preds) * 100
    f1 = f1_score(y_te, preds) * 100
    results[name] = {"accuracy": acc, "f1": f1, "model": mdl, "preds": preds}
    print(f"  {name.replace(chr(10), ' ')}: Accuracy={acc:.2f}%, F1={f1:.2f}%")

# Model Comparison
model_names = list(results.keys())
accs = [results[n]["accuracy"] for n in model_names]
f1s = [results[n]["f1"] for n in model_names]
x = np.arange(len(model_names))
width = 0.35
bar_colors_acc = ["#2980b9", "#27ae60", "#e67e22"]
bar_colors_f1 = ["#85c1e9", "#a9dfbf", "#f0b27a"]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle(
    "Model Comparison — Logistic Regression vs KNN vs Decision Tree",
    fontsize=15,
    fontweight="bold",
)

# Grouped bar — accuracy and F1
bars_a = axes[0].bar(
    x - width / 2,
    accs,
    width,
    label="Accuracy (%)",
    color=bar_colors_acc,
    edgecolor="white",
    linewidth=1.2,
)
bars_f = axes[0].bar(
    x + width / 2,
    f1s,
    width,
    label="F1 Score (%)",
    color=bar_colors_f1,
    edgecolor="white",
    linewidth=1.2,
)
for bar, val in zip(bars_a, accs):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{val:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
for bar, val in zip(bars_f, f1s):
    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{val:.1f}%",
        ha="center",
        va="bottom",
        fontsize=10,
    )
axes[0].set_title("Accuracy & F1 Score Comparison", fontsize=13, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(model_names, fontsize=11)
axes[0].set_ylabel("Score (%)", fontsize=11)
axes[0].set_ylim(0, max(accs + f1s) * 1.15)
axes[0].legend(fontsize=10)

# Horizontal accuracy-only bar (cleaner for report)
sorted_idx = np.argsort(accs)
sorted_names = [model_names[i].replace("\n", " ") for i in sorted_idx]
sorted_accs = [accs[i] for i in sorted_idx]
sorted_cols = [bar_colors_acc[i] for i in sorted_idx]
hbars = axes[1].barh(
    sorted_names,
    sorted_accs,
    color=sorted_cols,
    edgecolor="white",
    linewidth=1.2,
    height=0.45,
)
for bar, val in zip(hbars, sorted_accs):
    axes[1].text(
        val + 0.2,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.2f}%",
        va="center",
        fontsize=11,
        fontweight="bold",
    )
axes[1].set_title("Accuracy Ranking", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Accuracy (%)", fontsize=11)
axes[1].set_xlim(0, max(accs) * 1.2)
best_name = model_names[np.argmax(accs)].replace("\n", " ")
axes[1].set_title(
    f"Accuracy Ranking\n(Best: {best_name} @ {max(accs):.2f}%)",
    fontsize=12,
    fontweight="bold",
)

plt.tight_layout()
plt.savefig(f"{OUT}fig13_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("[SAVED] fig13_model_comparison.png")

# Update stats file
stats2 = stats.copy()
best_model = max(results, key=lambda n: results[n]["accuracy"])
stats2["best_model"] = best_model.replace("\n", " ")
stats2["best_acc"] = round(results[best_model]["accuracy"], 2)
stats2["lr_acc"] = round(results["Logistic\nRegression"]["accuracy"], 2)
stats2["knn_acc"] = round(results["K-Nearest\nNeighbors"]["accuracy"], 2)
stats2["dt_acc"] = round(results["Decision\nTree"]["accuracy"], 2)
stats2["n_clusters"] = 3
stats2["cluster_names"] = cluster_names
stats2["cluster_churn"] = {n: round(r, 1) for n, r, _ in cluster_churn}
stats2["classifiers"] = {
    name.replace("\n", " "): {"accuracy_pct": round(r["accuracy"], 2), "churn_f1_pct": round(r["f1"], 2)}
    for name, r in results.items()
}
with open(os.path.join(BASE, "data", "stats.json"), "w", encoding="utf-8") as output:
    json.dump(stats2, output, indent=2)
    output.write("\n")
print("\n[DONE] All new figures saved. Stats updated.")
print(f"  LR Accuracy  : {stats2['lr_acc']}%")
print(f"  KNN Accuracy : {stats2['knn_acc']}%")
print(f"  DT Accuracy  : {stats2['dt_acc']}%")
print(f"  Best Model   : {stats2['best_model']} @ {stats2['best_acc']}%")
