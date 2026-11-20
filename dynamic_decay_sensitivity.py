
"""Sensitivity analysis for dynamic RFM segmentation decay half-life.

Inputs:
    vaultit_customers.csv
    vaultit_transactions.csv

Output:
    outputs/tables/dynamic_decay_sensitivity_summary.csv

Purpose:
    Compare customer segment mobility using fixed decay half-lives
    of 45, 90 and 180 days.

    The 45-day baseline matches the intended setting of 4.4.py.
    Results are used to prepare Table 4.5 in the thesis.
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans


# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CUSTOMERS_FILE = BASE_DIR / "vaultit_customers.csv"
TRANSACTIONS_FILE = BASE_DIR / "vaultit_transactions.csv"

PROJECT_ROOT = BASE_DIR.parent
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

OBSERVATION_START = pd.Timestamp("2025-01-01")
OBSERVATION_END_EXCLUSIVE = pd.Timestamp("2025-12-31")

N_SEGMENTS = 3
RANDOM_STATE = 126
N_INIT = 20

RFM_WEIGHTS = {
    "recency": 0.3,
    "frequency": 0.4,
    "monetary": 0.3,
}

SEGMENT_NAMES = [
    "Segment 1 — Low RFM score",
    "Segment 2 — Middle RFM score",
    "Segment 3 — High RFM score",
]

# All scenarios use fixed half-lives.
SCENARIOS = [
    {"label": "45 days (baseline)", "days": 45.0},
    {"label": "90 days", "days": 90.0},
    {"label": "180 days", "days": 180.0},
]


# ============================================================
# HELPERS
# ============================================================

def scale_to_1_5(
    values: pd.Series,
    higher_is_better: bool
) -> pd.Series:
    """Scale an RFM measure to a continuous range from 1 to 5."""

    values = pd.to_numeric(values, errors="coerce").astype(float)

    minimum = values.min()
    maximum = values.max()

    if pd.isna(minimum) or pd.isna(maximum):
        raise ValueError(
            "Cannot scale an RFM feature with no valid values."
        )

    if np.isclose(maximum, minimum):
        return pd.Series(3.0, index=values.index)

    if higher_is_better:
        scaled = (
            1 + 4 * (values - minimum) / (maximum - minimum)
        )
    else:
        scaled = (
            1 + 4 * (maximum - values) / (maximum - minimum)
        )

    return scaled.clip(1, 5)


# ============================================================
# BUILD CUSTOMER-LEVEL RFM MEASURES FOR EACH WINDOW
# ============================================================

def build_window_features(
    transactions: pd.DataFrame,
    customer_ids: list[str],
    half_life_days: float,
) -> pd.DataFrame:

    window_records = []

    window_periods = pd.period_range(
        "2025-03",
        "2025-12",
        freq="M"
    )

    for window_index, end_period in enumerate(window_periods):

        # Example:
        # March 2025 uses January-March.
        # April 2025 uses February-April.

        window_start = (
            end_period - 2
        ).start_time.normalize()

        window_end_date = end_period.end_time.normalize()

        window_end_exclusive = (
            end_period + 1
        ).start_time

        # Transactions within the current three-month window.
        in_window = transactions.loc[
            (transactions["transaction_timestamp"] >= window_start)
            & (
                transactions["transaction_timestamp"]
                < window_end_exclusive
            )
        ].copy()

        # Raw frequency within the three-month window.
        frequency = (
            in_window.groupby("customer_id")
            .size()
            .reindex(customer_ids, fill_value=0)
        )

        # Raw monetary value within the three-month window.
        monetary = (
            in_window.groupby("customer_id")["transaction_amount"]
            .sum()
            .reindex(customer_ids, fill_value=0.0)
        )

        # Exponential transaction decay.
        if not in_window.empty:

            days_before_window_end = (
                window_end_date - in_window["transaction_date"]
            ).dt.days.clip(lower=0)

            in_window["decay_weight"] = np.power(
                0.5,
                days_before_window_end / half_life_days
            )

            in_window["decayed_amount"] = (
                in_window["transaction_amount"]
                * in_window["decay_weight"]
            )

            decayed_frequency = (
                in_window.groupby("customer_id")["decay_weight"]
                .sum()
                .reindex(customer_ids, fill_value=0.0)
            )

            decayed_monetary = (
                in_window.groupby("customer_id")["decayed_amount"]
                .sum()
                .reindex(customer_ids, fill_value=0.0)
            )

        else:
            decayed_frequency = pd.Series(
                0.0, index=customer_ids
            )

            decayed_monetary = pd.Series(
                0.0, index=customer_ids
            )

        # Recency: days since the last transaction available
        # up to the end of the current observation window.
        history_to_date = transactions.loc[
            transactions["transaction_timestamp"]
            < window_end_exclusive
        ]

        last_transaction_date = (
            history_to_date.groupby("customer_id")["transaction_date"]
            .max()
            .reindex(customer_ids)
        )

        no_prior_transaction = last_transaction_date.isna()

        elapsed_since_start = (
            window_end_date - OBSERVATION_START
        ).days

        last_transaction_date = last_transaction_date.fillna(
            OBSERVATION_START
        )

        recency = (
            window_end_date - last_transaction_date
        ).dt.days.astype(float)

        recency.loc[no_prior_transaction] = float(
            elapsed_since_start
        )

        window_df = pd.DataFrame({
            "customer_id": customer_ids,
            "window_index": window_index,
            "rfm_recency_days": recency.to_numpy(),
            "rfm_frequency_3m": frequency.to_numpy(dtype=float),
            "rfm_monetary_3m": monetary.to_numpy(dtype=float),
            "rfm_frequency_decay": decayed_frequency.to_numpy(dtype=float),
            "rfm_monetary_decay": decayed_monetary.to_numpy(dtype=float),
        })

        window_records.append(window_df)

    assignments = pd.concat(
        window_records,
        ignore_index=True
    )

    expected_rows = len(customer_ids) * len(window_periods)

    if len(assignments) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows:,} customer-window observations "
            f"but obtained {len(assignments):,}."
        )

    return assignments


# ============================================================
# FIT THE THREE DYNAMIC SEGMENTS
# ============================================================

def fit_dynamic_segments(
    assignments: pd.DataFrame
) -> pd.DataFrame:

    assignments = assignments.copy()

    assignments["r_score"] = scale_to_1_5(
        assignments["rfm_recency_days"],
        higher_is_better=False
    )

    assignments["f_score"] = scale_to_1_5(
        assignments["rfm_frequency_decay"],
        higher_is_better=True
    )

    assignments["m_score"] = scale_to_1_5(
        assignments["rfm_monetary_decay"],
        higher_is_better=True
    )

    # Weighted RFM score.
    assignments["weighted_rfm_score"] = (
        RFM_WEIGHTS["recency"] * assignments["r_score"]
        + RFM_WEIGHTS["frequency"] * assignments["f_score"]
        + RFM_WEIGHTS["monetary"] * assignments["m_score"]
    )

    # One K-means model fitted to all customer-window observations.
    model = KMeans(
        n_clusters=N_SEGMENTS,
        random_state=RANDOM_STATE,
        n_init=N_INIT,
    )

    assignments["cluster_id"] = model.fit_predict(
        assignments[["weighted_rfm_score"]]
    )

    # Order clusters by their weighted RFM score.
    centres = model.cluster_centers_.reshape(-1)

    cluster_order = np.argsort(centres)

    cluster_to_segment = {
        int(cluster_order[rank]): SEGMENT_NAMES[rank]
        for rank in range(N_SEGMENTS)
    }

    assignments["segment"] = (
        assignments["cluster_id"].map(cluster_to_segment)
    )

    return assignments


# ============================================================
# CALCULATE CUSTOMER MOBILITY
# ============================================================

def calculate_mobility(
    assignments: pd.DataFrame,
    customer_ids: list[str],
    scenario_label: str,
) -> dict:

    # One row per customer and one column per window.
    wide_segments = assignments.pivot(
        index="customer_id",
        columns="window_index",
        values="segment"
    ).reindex(
        index=customer_ids,
        columns=range(10)
    )

    if wide_segments.isna().any().any():
        raise RuntimeError(
            "Some customers are missing one or more window assignments."
        )

    # Count segment changes across the nine transitions.
    changes = (
        wide_segments.iloc[:, 1:].to_numpy()
        != wide_segments.iloc[:, :-1].to_numpy()
    ).sum(axis=1)

    total_customers = len(customer_ids)

    changed_at_least_once = int(
        (changes > 0).sum()
    )

    never_changed = int(
        (changes == 0).sum()
    )

    total_changed_transitions = int(
        changes.sum()
    )

    total_adjacent_transitions = (
        total_customers * 9
    )

    # Calculate the four measures needed for Table 4.5.
    summary_row = {
        "Decay half-life setting": scenario_label,

        "Customers changing at least once (%)": (
            changed_at_least_once / total_customers * 100
        ),

        "Customers never changing (%)": (
            never_changed / total_customers * 100
        ),

        "Mean changes per customer": float(
            np.mean(changes)
        ),

        "Adjacent-window change rate (%)": (
            total_changed_transitions
            / total_adjacent_transitions * 100
        ),
    }

    return summary_row


# ============================================================
# LOAD AND VALIDATE THE DATA
# ============================================================

for required_file in (
    CUSTOMERS_FILE,
    TRANSACTIONS_FILE
):

    if not required_file.exists():
        raise FileNotFoundError(
            f"Required file was not found: {required_file}"
        )

customers_source = pd.read_csv(CUSTOMERS_FILE)

transactions = pd.read_csv(TRANSACTIONS_FILE)

if "customer_id" not in customers_source.columns:
    raise ValueError(
        "Customer file is missing the customer_id column."
    )

required_transaction_columns = {
    "customer_id",
    "transaction_timestamp",
    "transaction_amount",
}

missing_columns = (
    required_transaction_columns - set(transactions.columns)
)

if missing_columns:
    raise ValueError(
        f"Transaction file is missing columns: {sorted(missing_columns)}"
    )

# Prepare unique customer IDs.
customers = customers_source[["customer_id"]].dropna().copy()

customers["customer_id"] = (
    customers["customer_id"].astype(str)
)

customers = (
    customers.drop_duplicates()
    .sort_values("customer_id")
    .reset_index(drop=True)
)

customer_ids = customers["customer_id"].tolist()

# Prepare transaction records.
transactions["customer_id"] = (
    transactions["customer_id"].astype(str)
)

transactions["transaction_timestamp"] = pd.to_datetime(
    transactions["transaction_timestamp"],
    errors="coerce"
)

transactions["transaction_amount"] = pd.to_numeric(
    transactions["transaction_amount"],
    errors="coerce"
)

transactions["transaction_date"] = (
    transactions["transaction_timestamp"].dt.normalize()
)

# Exclude invalid transactions and references.
valid_mask = (
    transactions["transaction_timestamp"].notna()
    & transactions["transaction_amount"].notna()
    & (transactions["transaction_amount"] > 0)
    & transactions["customer_id"].isin(customer_ids)
)

transactions = transactions.loc[valid_mask].copy()

# Restrict the analysis to 2025.
outside_period_count = int(
    (
        (transactions["transaction_timestamp"] < OBSERVATION_START)
        | (
            transactions["transaction_timestamp"]
            >= OBSERVATION_END_EXCLUSIVE
        )
    ).sum()
)

transactions = transactions.loc[
    (transactions["transaction_timestamp"] >= OBSERVATION_START)
    & (
        transactions["transaction_timestamp"]
        < OBSERVATION_END_EXCLUSIVE
    )
].copy()

if customers.empty:
    raise ValueError(
        "The customer file contains no customer IDs."
    )

if transactions.empty:
    raise ValueError(
        "No valid transactions were found in the 2025 period."
    )


# ============================================================
# RUN EACH DECAY SCENARIO
# ============================================================

print("=" * 88)
print("DYNAMIC RFM DECAY HALF-LIFE SENSITIVITY ANALYSIS")
print("=" * 88)

print(f"Customers analysed: {len(customers):,}")
print(f"Valid 2025 transactions analysed: {len(transactions):,}")
print(f"Transactions outside 2025 excluded: {outside_period_count:,}")

print("Windows: 10 overlapping three-calendar-month windows")
print("RFM weights: recency = 0.3; frequency = 0.4; monetary = 0.3")
print("K-means: 3 segments fitted to pooled weighted RFM scores")
print("Scenarios: fixed 45-, 90- and 180-day half-lives")

summary_rows = []

for scenario in SCENARIOS:

    label = scenario["label"]
    half_life_days = scenario["days"]

    print("\n" + "-" * 88)
    print(f"RUNNING SCENARIO: {label}")
    print("-" * 88)

    assignments = build_window_features(
        transactions,
        customer_ids,
        half_life_days
    )

    assignments = fit_dynamic_segments(assignments)

    summary_row = calculate_mobility(
        assignments,
        customer_ids,
        label
    )

    summary_rows.append(summary_row)

    print(
        f"Customer-window observations: {len(assignments):,}"
    )

    print(
        "Customers changing at least once: "
        f"{summary_row['Customers changing at least once (%)']:.2f}%"
    )

    print(
        "Customers never changing: "
        f"{summary_row['Customers never changing (%)']:.2f}%"
    )

    print(
        "Mean changes per customer: "
        f"{summary_row['Mean changes per customer']:.2f}"
    )

    print(
        "Adjacent-window change rate: "
        f"{summary_row['Adjacent-window change rate (%)']:.2f}%"
    )


# ============================================================
# SAVE THE FINAL SENSITIVITY RESULTS
# ============================================================

summary = pd.DataFrame(summary_rows)

summary_path = (
    TABLES_DIR / "dynamic_decay_sensitivity_summary.csv"
)

summary.round(2).to_csv(
    summary_path,
    index=False
)

print(f"\nSensitivity results saved to: {summary_path}")


# ============================================================
# FINAL CONSOLE SUMMARY
# ============================================================

print("\n" + "=" * 88)
print("DECAY HALF-LIFE SENSITIVITY SUMMARY")
print("=" * 88)

print(
    summary.to_string(
        index=False,
        formatters={
            "Customers changing at least once (%)": "{:.2f}%".format,
            "Customers never changing (%)": "{:.2f}%".format,
            "Mean changes per customer": "{:.2f}".format,
            "Adjacent-window change rate (%)": "{:.2f}%".format,
        }
    )
)

print("\nInterpretation:")
print(
    "The 45-day scenario is the baseline. "
    "The 90-day and 180-day scenarios test the effect "
    "of longer transaction-decay half-lives."
)

print(
    "All scenarios use the same customer base, rolling windows, "
    "RFM weights and K-means settings."
)

print("\nSensitivity analysis completed.")
print("Source CSV files were not modified.")
