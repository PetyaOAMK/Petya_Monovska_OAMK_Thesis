"""Chapter 4.4: Dynamic RFM segmentation using rolling (overlapping) three-month windows.

Input files:
    vaultit_customers.csv
    vaultit_transactions.csv

Outputs:
    outputs/figures/figure_4_9_dynamic_segment_composition.png
    outputs/figures/figure_4_10_customer_segment_mobility.png
    outputs/tables/table_4_4_transition_matrix_percent.csv
    outputs/tables/table_4_4_transition_matrix_counts.csv
    outputs/tables/table_4_4_transition_matrix_percent.png
    outputs/tables/table_4_5_dynamic_segment_profiles.csv
    outputs/tables/table_4_5_dynamic_segment_profiles.png
    outputs/tables/dynamic_customer_window_assignments.csv
    outputs/tables/dynamic_segment_composition_by_window.csv
    outputs/tables/dynamic_customer_mobility_distribution.csv

"""

from pathlib import Path
import calendar
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CUSTOMERS_FILE = BASE_DIR / "vaultit_customers.csv"
TRANSACTIONS_FILE = BASE_DIR / "vaultit_transactions.csv"
PROJECT_ROOT = BASE_DIR.parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)

OBSERVATION_START = pd.Timestamp("2025-01-01")
OBSERVATION_END_EXCLUSIVE = pd.Timestamp("2025-12-31")
N_SEGMENTS = 3
RANDOM_STATE = 126
N_INIT = 20

NAVY = "#1F3B57"
BLUE = "#4C72B0"
LIGHT_BLUE = "#A9C6E6"
PALE_BLUE = "#E8F0F7"
MID_BLUE = "#739BC8"
GREY = "#666666"
SEGMENT_COLORS = [NAVY, BLUE, LIGHT_BLUE]


# ============================================================
# HELPERS
# ============================================================

def save_figure(fig, destination: Path) -> None:
    fig.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {destination}")


def scale_to_1_5(values: pd.Series, higher_is_better: bool) -> pd.Series:

    values = pd.to_numeric(values, errors="coerce").astype(float)
    minimum = values.min()
    maximum = values.max()
    if pd.isna(minimum) or pd.isna(maximum):
        raise ValueError("Cannot scale an RFM feature with no valid values.")
    if np.isclose(maximum, minimum):
        return pd.Series(3.0, index=values.index)
    if higher_is_better:
        scaled = 1 + 4 * (values - minimum) / (maximum - minimum)
    else:
        scaled = 1 + 4 * (maximum - values) / (maximum - minimum)
    return scaled.clip(1, 5)


def save_table_png(
    df: pd.DataFrame,
    destination: Path,
    title: str,
    row_label: str = "Segment",
    percentage_format: bool = False,
) -> None:
    display_df = df.copy()
    if percentage_format:
        display_df = display_df.apply(
            lambda column: column.map(
                lambda value: "" if pd.isna(value) else f"{value:.2f}%"
            )
        )
    else:
        for col in display_df.columns:
            if pd.api.types.is_numeric_dtype(display_df[col]):
                if "Customers appearing" in str(col):
                    display_df[col] = display_df[col].map(
                        lambda value: "" if pd.isna(value) else f"{value:,.0f}"
                    )
                else:
                    display_df[col] = display_df[col].map(
                        lambda value: "" if pd.isna(value) else f"{value:,.2f}"
                    )

    nrows, ncols = display_df.shape
    fig_height = max(3.2, 0.48 * (nrows + 1))
    fig_width = max(10, 2.1 * (ncols + 1))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    fig.suptitle(title, fontsize=14, fontweight="bold", color=NAVY, y=0.98)

    table = ax.table(
        cellText=display_df.values,
        rowLabels=display_df.index.astype(str),
        colLabels=display_df.columns.astype(str),
        cellLoc="center",
        rowLoc="center",
        loc="center",
        bbox=[0.02, 0.02, 0.96, 0.86],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_linewidth(0.8)
        cell.PAD = 0.04
        if row == 0 or col == -1:
            cell.set_facecolor(NAVY)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor(PALE_BLUE if row % 2 == 1 else "white")
    save_figure(fig, destination)


# ============================================================
# LOAD AND VALIDATE THE LATEST CSV FILES
# ============================================================

for required_file in (CUSTOMERS_FILE, TRANSACTIONS_FILE):
    if not required_file.exists():
        print(f"ERROR: Required file was not found: {required_file}")
        print("Place this script in data_generation beside the current CSV files.")
        sys.exit(1)

customers = pd.read_csv(CUSTOMERS_FILE)
transactions = pd.read_csv(TRANSACTIONS_FILE)

required_customer_cols = {"customer_id"}
required_transaction_cols = {
    "customer_id", "transaction_timestamp", "transaction_amount"
}
missing_customer_cols = required_customer_cols - set(customers.columns)
missing_transaction_cols = required_transaction_cols - set(transactions.columns)
if missing_customer_cols:
    raise ValueError(f"Customer file is missing columns: {sorted(missing_customer_cols)}")
if missing_transaction_cols:
    raise ValueError(f"Transaction file is missing columns: {sorted(missing_transaction_cols)}")

customers = customers[["customer_id"]].dropna().copy()
customers["customer_id"] = customers["customer_id"].astype(str)
customers = customers.drop_duplicates().sort_values("customer_id").reset_index(drop=True)
customer_ids = customers["customer_id"].tolist()

transactions = transactions.copy()
transactions["customer_id"] = transactions["customer_id"].astype(str)
transactions["transaction_timestamp"] = pd.to_datetime(
    transactions["transaction_timestamp"], errors="coerce"
)
transactions["transaction_amount"] = pd.to_numeric(
    transactions["transaction_amount"], errors="coerce"
)

invalid_timestamp_count = int(transactions["transaction_timestamp"].isna().sum())
invalid_amount_count = int(
    (transactions["transaction_amount"].isna()
     | (transactions["transaction_amount"] <= 0)).sum()
)
valid_mask = (
    transactions["transaction_timestamp"].notna()
    & transactions["transaction_amount"].notna()
    & (transactions["transaction_amount"] > 0)
    & transactions["customer_id"].isin(customer_ids)
)
transactions = transactions.loc[valid_mask].copy()
transactions["transaction_date"] = transactions["transaction_timestamp"].dt.normalize()

outside_period_count = int(
    (
        (transactions["transaction_timestamp"] < OBSERVATION_START)
        | (transactions["transaction_timestamp"] >= OBSERVATION_END_EXCLUSIVE)
    ).sum()
)
transactions = transactions.loc[
    (transactions["transaction_timestamp"] >= OBSERVATION_START)
    & (transactions["transaction_timestamp"] < OBSERVATION_END_EXCLUSIVE)
].copy()

if customers.empty:
    raise ValueError("The customer file contains no customer IDs.")
if transactions.empty:
    raise ValueError("No valid transactions were found in the 2025 observation period.")

print("=" * 88)
print("CHAPTER 4.4 — DYNAMIC RFM SEGMENTATION")
print("=" * 88)
print(f"Customer file: {CUSTOMERS_FILE}")
print(f"Transaction file: {TRANSACTIONS_FILE}")
print(f"Customers analysed: {len(customers):,}")
print(f"Valid 2025 transactions analysed: {len(transactions):,}")
print(f"Invalid timestamps excluded: {invalid_timestamp_count:,}")
print(f"Invalid/non-positive amounts excluded: {invalid_amount_count:,}")
print(f"Transactions outside 2025 excluded: {outside_period_count:,}")
print("Window design: 10 overlapping three-calendar-month windows, stepped monthly")
print("RFM weights: recency = 0.3; frequency = 0.4; monetary = 0.3")
print("Transaction decay: exponential; half-life = half the length of each 3-month window")
print(f"Number of score-based segments: {N_SEGMENTS}")


# ============================================================
# BUILD CUSTOMER-LEVEL RFM MEASURES FOR EACH ROLLING WINDOW
# ============================================================

window_records = []
window_metadata = []

for window_index, end_period in enumerate(
    pd.period_range("2025-03", "2025-12", freq="M")
):
    # Example: Mar 2025 uses Jan 1-Mar 31; Apr 2025 uses Feb 1-Apr 30.
    window_start = (end_period - 2).start_time.normalize()
    window_end_date = end_period.end_time.normalize()
    window_end_exclusive = (end_period + 1).start_time
    window_label = end_period.strftime("%b %Y")

    in_window = transactions.loc[
        (transactions["transaction_timestamp"] >= window_start)
        & (transactions["transaction_timestamp"] < window_end_exclusive)
    ]

    frequency = (
        in_window.groupby("customer_id").size().reindex(customer_ids, fill_value=0)
    )
    monetary = (
        in_window.groupby("customer_id")["transaction_amount"]
        .sum()
        .reindex(customer_ids, fill_value=0.0)
    )


    window_length_days = max((window_end_date - window_start).days + 1, 1)
    decay_half_life_days = window_length_days / 2.0
    if not in_window.empty:
        days_before_window_end = (
            window_end_date - in_window["transaction_date"]
        ).dt.days.clip(lower=0)
        in_window = in_window.copy()
        in_window["decay_weight"] = np.power(
            0.5, days_before_window_end / decay_half_life_days
        )
        in_window["decayed_amount"] = (
            in_window["transaction_amount"] * in_window["decay_weight"]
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
        decayed_frequency = pd.Series(0.0, index=customer_ids)
        decayed_monetary = pd.Series(0.0, index=customer_ids)


    history_to_date = transactions.loc[
        transactions["transaction_timestamp"] < window_end_exclusive
    ]
    last_transaction_date = (
        history_to_date.groupby("customer_id")["transaction_date"]
        .max()
        .reindex(customer_ids)
    )
    no_prior_transaction = last_transaction_date.isna()
    elapsed_since_start = (window_end_date - OBSERVATION_START).days
    last_transaction_date = last_transaction_date.fillna(OBSERVATION_START)
    recency = (window_end_date - last_transaction_date).dt.days.astype(float)

    recency.loc[no_prior_transaction] = float(elapsed_since_start)

    window_df = pd.DataFrame({
        "customer_id": customer_ids,
        "window_index": window_index,
        "window": window_label,
        "window_start": window_start.date().isoformat(),
        "window_end": window_end_date.date().isoformat(),
        "rfm_recency_days": recency.to_numpy(),
        "rfm_frequency_3m": frequency.to_numpy(dtype=float),
        "rfm_monetary_3m": monetary.to_numpy(dtype=float),
        "rfm_frequency_decay": decayed_frequency.to_numpy(dtype=float),
        "rfm_monetary_decay": decayed_monetary.to_numpy(dtype=float),
        "decay_half_life_days": float(decay_half_life_days),
    })
    window_records.append(window_df)
    window_metadata.append({
        "window_index": window_index,
        "window": window_label,
        "window_start": window_start.date().isoformat(),
        "window_end": window_end_date.date().isoformat(),
        "transactions_in_window": int(len(in_window)),
    })

assignments = pd.concat(window_records, ignore_index=True)
window_metadata_df = pd.DataFrame(window_metadata)

expected_rows = len(customers) * len(window_metadata_df)
if len(assignments) != expected_rows:
    raise RuntimeError(
        f"Expected {expected_rows:,} customer-window rows but got {len(assignments):,}."
    )


# ============================================================
# SCALE RFM MEASURES AND CALCULATE WEIGHTED SCORE
# ============================================================


assignments["r_score"] = scale_to_1_5(
    assignments["rfm_recency_days"], higher_is_better=False
)
assignments["f_score"] = scale_to_1_5(
    assignments["rfm_frequency_decay"], higher_is_better=True
)
assignments["m_score"] = scale_to_1_5(
    assignments["rfm_monetary_decay"], higher_is_better=True
)
assignments["weighted_rfm_score"] = (
    0.3 * assignments["r_score"]
    + 0.4 * assignments["f_score"]
    + 0.3 * assignments["m_score"]
)


model = KMeans(n_clusters=N_SEGMENTS, random_state=RANDOM_STATE, n_init=N_INIT)
assignments["cluster_id"] = model.fit_predict(
    assignments[["weighted_rfm_score"]]
)
centres = model.cluster_centers_.reshape(-1)
cluster_order = np.argsort(centres)
segment_names = [
    "Segment 1 — Low RFM score",
    "Segment 2 — Middle RFM score",
    "Segment 3 — High RFM score",
]
cluster_to_segment = {
    int(cluster_order[rank]): segment_names[rank]
    for rank in range(N_SEGMENTS)
}
assignments["segment"] = assignments["cluster_id"].map(cluster_to_segment)
segment_order = segment_names

assignments_path = TABLES_DIR / "dynamic_customer_window_assignments.csv"
assignments.to_csv(assignments_path, index=False)
print(f"Saved: {assignments_path}")


# =============================
# TABLE 4.4 — TRANSITION MATRIX
# =============================

wide_segments = assignments.pivot(
    index="customer_id", columns="window_index", values="segment"
).reindex(index=customer_ids, columns=range(len(window_metadata_df)))

transition_counts = pd.DataFrame(0, index=segment_order, columns=segment_order, dtype=int)
for index in range(len(window_metadata_df) - 1):
    previous_segment = wide_segments[index]
    next_segment = wide_segments[index + 1]
    pair_counts = pd.crosstab(previous_segment, next_segment)
    pair_counts = pair_counts.reindex(
        index=segment_order, columns=segment_order, fill_value=0
    )
    transition_counts += pair_counts.astype(int)

row_totals = transition_counts.sum(axis=1).replace(0, np.nan)
transition_percent = transition_counts.div(row_totals, axis=0).mul(100).fillna(0)

transition_counts_path = TABLES_DIR / "table_4_4_transition_matrix_counts.csv"
transition_percent_path = TABLES_DIR / "table_4_4_transition_matrix_percent.csv"
transition_counts.to_csv(transition_counts_path, index_label="Segment at previous window")
transition_percent.round(2).to_csv(
    transition_percent_path, index_label="Segment at previous window"
)
print(f"Saved: {transition_counts_path}")
print(f"Saved: {transition_percent_path}")
save_table_png(
    transition_percent,
    TABLES_DIR / "table_4_4_transition_matrix_percent.png",
    "Table 4.4: Customer Segment Transition Matrix (%)",
    percentage_format=True,
)


# ============================================================
# TABLE 4.5 — AVERAGE CHARACTERISTICS OF EACH DYNAMIC SEGMENT
# ============================================================

profile = (
    assignments.groupby("segment", observed=False)
    .agg(
        observations=("customer_id", "size"),
        unique_customers_ever=("customer_id", "nunique"),
        mean_weighted_rfm_score=("weighted_rfm_score", "mean"),
        mean_recency_days=("rfm_recency_days", "mean"),
        mean_frequency_3m=("rfm_frequency_3m", "mean"),
        mean_monetary_3m=("rfm_monetary_3m", "mean"),
        mean_frequency_decay=("rfm_frequency_decay", "mean"),
        mean_monetary_decay=("rfm_monetary_decay", "mean"),
    )
    .reindex(segment_order)
)
profile["observation_share_pct"] = profile["observations"] / len(assignments) * 100
profile = profile[[
    "observation_share_pct",
    "unique_customers_ever",
    "mean_weighted_rfm_score",
    "mean_recency_days",
    "mean_frequency_3m",
    "mean_monetary_3m",
    "mean_frequency_decay",
    "mean_monetary_decay",
]]
profile = profile.rename(columns={
    "observation_share_pct": "Observation share across all windows (%)",
    "unique_customers_ever": "Customers appearing in segment at least once",
    "mean_weighted_rfm_score": "Mean weighted RFM score",
    "mean_recency_days": "Mean recency (days)",
    "mean_frequency_3m": "Mean transactions per 3-month window",
    "mean_monetary_3m": "Mean raw monetary value per 3-month window",
    "mean_frequency_decay": "Mean decay-weighted frequency",
    "mean_monetary_decay": "Mean decay-weighted monetary value",
})
profile_path = TABLES_DIR / "table_4_5_dynamic_segment_profiles.csv"
profile.round(2).to_csv(profile_path, index_label="Dynamic segment")
print(f"Saved: {profile_path}")

save_table_png(
    profile,
    TABLES_DIR / "table_4_5_dynamic_segment_profiles.png",
    "Table 4.5: Average Characteristics of Dynamic RFM Segments",
)
profile_console = profile.rename(columns={
    "Observation share across all windows (%)": "Share (%)",
    "Customers appearing in segment at least once": "Customers ever",
    "Mean weighted RFM score": "Mean RFM score",
    "Mean recency (days)": "Recency (days)",
    "Mean transactions per 3-month window": "Tx / 3 months",
    "Mean raw monetary value per 3-month window": "Raw value / 3 months",
    "Mean decay-weighted frequency": "Decay-weighted frequency",
    "Mean decay-weighted monetary value": "Decay-weighted value",
})

print("\nTABLE 4.5 — AVERAGE CHARACTERISTICS OF EACH DYNAMIC SEGMENT")
print(profile_console.round(2).to_string())




# ============================================================
# FIGURE 4.9 — DYNAMIC SEGMENT COMPOSITION ACROSS WINDOWS
# ============================================================

composition = (
    assignments.groupby(["window_index", "window", "segment"], observed=False)
    .size()
    .rename("customers")
    .reset_index()
)
composition["share_pct"] = composition["customers"] / len(customers) * 100
composition_pivot = composition.pivot(
    index="window_index", columns="segment", values="share_pct"
).reindex(index=range(len(window_metadata_df)), columns=segment_order).fillna(0)
composition_pivot.index = [meta["window"] for meta in window_metadata]
composition_path = TABLES_DIR / "dynamic_segment_composition_by_window.csv"
composition_pivot.round(2).to_csv(composition_path, index_label="Window")
print(f"Saved: {composition_path}")

fig, ax = plt.subplots(figsize=(13, 6.5))
bottom = np.zeros(len(composition_pivot))
for segment, color in zip(segment_order, SEGMENT_COLORS):
    values = composition_pivot[segment].to_numpy()
    ax.bar(
        composition_pivot.index,
        values,
        bottom=bottom,
        label=segment,
        color=color,
        edgecolor="white",
        linewidth=0.5,
    )
    bottom += values
ax.set_title(
    "Figure 4.9: Dynamic RFM Segment Composition Across Rolling Windows",
    fontsize=14,
    fontweight="bold",
    color=NAVY,
    pad=14,
)
ax.set_xlabel("Three-month window ending")
ax.set_ylabel("Share of customers (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)
ax.tick_params(axis="x", rotation=35)
ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False, fontsize=8)
fig.tight_layout()
save_figure(fig, FIGURES_DIR / "figure_4_9_dynamic_segment_composition.png")


# ============================================================
# FIGURE 4.10 — CUSTOMER MOBILITY DURING THE OBSERVATION PERIOD
# ============================================================

change_counts = (
    wide_segments.iloc[:, 1:].to_numpy() != wide_segments.iloc[:, :-1].to_numpy()
).sum(axis=1)
mobility = pd.Series(change_counts, index=wide_segments.index, name="segment_changes")
changed_at_least_once_pct = float((mobility > 0).mean() * 100)
never_changed_pct = float((mobility == 0).mean() * 100)

mobility_categories = pd.cut(
    mobility,
    bins=[-1, 0, 1, 2, 3, np.inf],
    labels=["0 changes", "1 change", "2 changes", "3 changes", "4+ changes"],
    ordered=True,
)
mobility_summary = (
    mobility_categories.value_counts(sort=False)
    .rename_axis("Number of segment changes")
    .to_frame("Customers")
)
mobility_summary["Customer share (%)"] = (
    mobility_summary["Customers"] / len(customers) * 100
)
mobility_summary_path = TABLES_DIR / "dynamic_customer_mobility_distribution.csv"
mobility_summary.round(2).to_csv(mobility_summary_path)
print(f"Saved: {mobility_summary_path}")

fig, ax = plt.subplots(figsize=(10.5, 6))
bar_values = mobility_summary["Customer share (%)"].to_numpy()
bar_labels = mobility_summary.index.astype(str).tolist()
bars = ax.bar(bar_labels, bar_values, color=[NAVY, BLUE, MID_BLUE, LIGHT_BLUE, "#D9E4F0"])
ax.set_title(
    "Figure 4.10: Number of Segment Changes per Customer",
    fontsize=14,
    fontweight="bold",
    color=NAVY,
    pad=14,
)
ax.set_xlabel("Number of segment changes across successive windows")
ax.set_ylabel("Customers (%)")
ax.grid(axis="y", linestyle="--", alpha=0.25)
ax.set_axisbelow(True)
for bar, value in zip(bars, bar_values):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + max(bar_values) * 0.015,
        f"{value:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9,
    )
fig.tight_layout()
save_figure(fig, FIGURES_DIR / "figure_4_10_customer_segment_mobility.png")


# =============================
# SUMMARY
# =============================

highest_segment = segment_order[-1]
highest_segment_retention_pct = float(
    transition_percent.loc[highest_segment, highest_segment]
)

print("\n" + "=" * 88)
print("DYNAMIC SEGMENT PROFILES — MEANS ACROSS ALL CUSTOMER-WINDOW OBSERVATIONS")
print("=" * 88)
print(profile.to_string(float_format=lambda x: f"{x:,.2f}"))

print("\n" + "=" * 88)
print("TABLE 4.4 — TRANSITION MATRIX (ROW-NORMALISED PERCENTAGES)")
print("Each row shows the next-window distribution for customers in the prior segment.")
print("=" * 88)
print(transition_percent.round(2).to_string())

print("\n" + "=" * 88)
print("MOBILITY SUMMARY")
print("=" * 88)
print(f"Customers who changed segment at least once: {changed_at_least_once_pct:.2f}%")
print(f"Customers who never changed segment: {never_changed_pct:.2f}%")
print(
    "Highest-score segment one-step retention rate: "
    f"{highest_segment_retention_pct:.2f}%"
)
print(
    "Note: this retention rate is the share remaining in the highest-score segment "
    "from one window to the next, aggregated across all adjacent window pairs. "
    "It is not annual customer retention or observed churn."
)
print("\nFiles saved. No source CSVs were modified.")
