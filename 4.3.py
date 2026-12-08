"""Chapter 4.3: K-means cluster-count diagnostics.

Input:
    data_generation/vaultit_customers.csv

Outputs:
    outputs/figures/figure_4_7_elbow_method.png
    outputs/figures/figure_4_8_silhouette_analysis.png

"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CUSTOMERS_FILE = BASE_DIR / "vaultit_customers.csv"
PROJECT_ROOT = BASE_DIR.parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3B57"
BLUE = "#4C72B0"
LIGHT_BLUE = "#A9C6E6"

FEATURES = ["rfm_recency", "rfm_frequency", "rfm_monetary"]

K_VALUES = list(range(2, 11))

RANDOM_STATE = 126
N_INIT = 20


# ============================================================
# LOAD AND VALIDATE THE DATA
# ============================================================

if not CUSTOMERS_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {CUSTOMERS_FILE}. Place this script in the "
        "data_generation folder alongside vaultit_customers.csv."
    )

customers = pd.read_csv(CUSTOMERS_FILE)

missing_columns = [column for column in FEATURES if column not in customers.columns]
if missing_columns:
    raise ValueError(
        "The customer CSV is missing required clustering columns: "
        + ", ".join(missing_columns)
    )

if customers.empty:
    raise ValueError("The customer CSV contains no customer records.")

if customers[FEATURES].isna().any().any():
    raise ValueError(
        "Missing values were found in the RFM clustering columns. "
        "Resolve these before running K-means."
    )

X = customers[FEATURES].astype(float)

if len(X) <= max(K_VALUES):
    raise ValueError(
        f"At least {max(K_VALUES) + 1} customers are required for the "
        f"configured cluster-count range; found {len(X)}."
    )

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ============================================================
# RUN CANDIDATE K-MEANS MODELS
# ============================================================

inertias = []
silhouette_scores = []

for k in K_VALUES:
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )
    labels = model.fit_predict(X_scaled)

    inertias.append(model.inertia_)
    # Calculate the exact average silhouette score for all customers.
    score = silhouette_score(
        X_scaled,
        labels,
        metric="euclidean",
    )
    silhouette_scores.append(score)


# ============================================================
# FIGURE 4.7 — ELBOW METHOD
# ============================================================

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.plot(
    K_VALUES,
    inertias,
    marker="o",
    markersize=6,
    linewidth=2,
    color=BLUE,
)
ax.set_title(
    "Figure 4.7: Elbow Method for K-means Cluster Selection",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Within-cluster sum of squares (inertia)")
ax.set_xticks(K_VALUES)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()

destination = FIGURES_DIR / "figure_4_7_elbow_method.png"
fig.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {destination}")


# ============================================================
# FIGURE 4.8 — SILHOUETTE ANALYSIS
# ============================================================

best_silhouette_index = max(
    range(len(silhouette_scores)), key=silhouette_scores.__getitem__
)
best_silhouette_k = K_VALUES[best_silhouette_index]

fig, ax = plt.subplots(figsize=(8.5, 5.5))
ax.plot(
    K_VALUES,
    silhouette_scores,
    marker="o",
    markersize=6,
    linewidth=2,
    color=NAVY,
)
ax.scatter(
    [best_silhouette_k],
    [silhouette_scores[best_silhouette_index]],
    s=95,
    color=LIGHT_BLUE,
    edgecolors=NAVY,
    linewidths=1.2,
    zorder=3,
    label=(
        f"Highest score: k={best_silhouette_k} "
        f"({silhouette_scores[best_silhouette_index]:.3f})"
    ),
)
ax.set_title(
    "Figure 4.8: Average Silhouette Score by Number of Clusters",
    fontsize=13,
    fontweight="bold",
    pad=12,
)
ax.set_xlabel("Number of clusters (k)")
ax.set_ylabel("Average silhouette score")
ax.set_xticks(K_VALUES)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()

destination = FIGURES_DIR / "figure_4_8_silhouette_analysis.png"
fig.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print(f"Saved: {destination}")


# ============================================================
# CONSOLE SUMMARY — USE THIS TO CHOOSE K ALONGSIDE THE PLOTS
# ============================================================

results = pd.DataFrame({
    "k": K_VALUES,
    "inertia": inertias,
    "silhouette_score": silhouette_scores,
})

print("\n" + "=" * 78)
print("CHAPTER 4.3 — K-MEANS CLUSTER-COUNT DIAGNOSTICS")
print("=" * 78)
print(f"Customers analysed: {len(customers):,}")
print(f"Features: {', '.join(FEATURES)}")
print("Features standardised before K-means: Yes")
print(f"Silhouette scores calculated using all {len(customers):,} customers for each candidate solution.")
print("\nScores by candidate cluster count:")
print(results.to_string(index=False, formatters={
    "inertia": "{:,.2f}".format,
    "silhouette_score": "{:.4f}".format,
}))
print(
    f"\nHighest silhouette score: k={best_silhouette_k} "
    f"(score={silhouette_scores[best_silhouette_index]:.4f})"
)
print(
    "Review the Elbow and Silhouette plots together before choosing the final k. "
    "The highest silhouette score is a candidate, not an automatic final decision."
)
print(f"\nFigures saved to: {FIGURES_DIR}")
print("Diagnostics completed. No source data or saved cluster assignments were changed.")
