"""Chapter 4.3: Compare K-means candidate cluster profiles.

Input:
    data_generation/vaultit_customers.csv

Purpose:
    Compare K-means candidate cluster profiles for k=2, k=3, k=4 and k=5
    before selecting the final static segmentation solution.



"""

from pathlib import Path

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CUSTOMERS_FILE = BASE_DIR / "vaultit_customers.csv"

FEATURES = ["rfm_recency", "rfm_frequency", "rfm_monetary"]
CANDIDATE_K_VALUES = [2, 3, 4,5]
RANDOM_STATE = 126
N_INIT = 20


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

if not CUSTOMERS_FILE.exists():
    raise FileNotFoundError(
        f"Could not find {CUSTOMERS_FILE}."
    )

customers = pd.read_csv(CUSTOMERS_FILE)

required_columns = FEATURES + ["customer_id"]
missing_columns = [column for column in required_columns if column not in customers.columns]
if missing_columns:
    raise ValueError(
        "The customer CSV is missing required columns: "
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
X_scaled = StandardScaler().fit_transform(X)

has_indicator = "churn_indicator_lagged" in customers.columns


# ============================================================
# FIT CANDIDATE MODELS AND PRINT CLUSTER PROFILES
# ============================================================

print("\n" + "=" * 88)
print("CHAPTER 4.3 — COMPARING K-MEANS CANDIDATE CLUSTER PROFILES")
print("=" * 88)
print(f"Customers analysed: {len(customers):,}")
print(f"Clustering features: {', '.join(FEATURES)}")
print("Features standardised before clustering: Yes")
print("Candidate solutions: k=2, k=3, k=4 and k=5")
print("Note: cluster numbers are arbitrary and can differ between solutions.")

for k in CANDIDATE_K_VALUES:
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )
    labels = model.fit_predict(X_scaled)

    profile_data = customers.copy()
    profile_data["cluster"] = labels

    aggregation = {
        "customers": ("customer_id", "size"),
        "customer_share_pct": ("customer_id", lambda s: len(s) / len(customers) * 100),
        "mean_recency_days": ("rfm_recency", "mean"),
        "mean_frequency": ("rfm_frequency", "mean"),
        "mean_monetary": ("rfm_monetary", "mean"),
    }

    if has_indicator:
        aggregation["indicator_share_pct"] = (
            "churn_indicator_lagged",
            lambda s: s.mean() * 100,
        )

    profile = profile_data.groupby("cluster").agg(**aggregation)

    profile = profile.sort_values("mean_monetary", ascending=False)

    print("\n" + "-" * 88)
    print(f"CANDIDATE SOLUTION: k={k}")
    print("Cluster profiles (sorted by mean monetary value, highest first):")
    print(profile.to_string(float_format=lambda value: f"{value:,.2f}"))

    smallest_share = profile["customer_share_pct"].min()
    largest_share = profile["customer_share_pct"].max()
    print(
        f"Cluster-size range: {profile['customers'].min():,} to "
        f"{profile['customers'].max():,} customers "
        f"({smallest_share:.2f}% to {largest_share:.2f}% of the base)"
    )

print("\n" + "=" * 88)
print("Review whether each solution produces distinct, interpretable profiles and usable cluster sizes.")
print("Combine this with the Elbow and Silhouette diagnostics; do not choose k from one score alone.")
# ============================================================
# FINAL STATIC K-MEANS SOLUTION — K = 3
# ============================================================

FINAL_K = 3

final_model = KMeans(
    n_clusters=FINAL_K,
    random_state=RANDOM_STATE,
    n_init=N_INIT,
)

final_labels = final_model.fit_predict(X_scaled)

static_assignments = customers.copy()
static_assignments["static_cluster_id"] = final_labels

OUTPUT_TABLES_DIR = BASE_DIR.parent / "outputs" / "tables"
OUTPUT_TABLES_DIR.mkdir(parents=True, exist_ok=True)

assignments_path = (
    OUTPUT_TABLES_DIR / "static_kmeans_customer_assignments.csv"
)

static_assignments.to_csv(assignments_path, index=False)

print("\nFINAL STATIC K-MEANS ASSIGNMENTS")
print(f"Selected number of clusters: {FINAL_K}")
print(f"Customers assigned: {len(static_assignments):,}")
print("\nCustomer counts by cluster:")
print(static_assignments["static_cluster_id"].value_counts().sort_index())
print(f"\nAssignments saved to: {assignments_path}")
print("Final static K-means analysis completed.")
