"""Chapter 4.1: Exploratory Data Analysis and Dataset Validation.

---> Inputs generated from dataset_generation.py):
    vaultit_customers.csv
    vaultit_transactions.csv

---> Outputs:
    outputs/tables/table_4_1_validation.png
    outputs/figures/figure_4_1.png
                    figure_4_2.png
                    figure_4_3.png
                    figure_4_4.png


"""

from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# PATHS AND SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CUSTOMERS_FILE = BASE_DIR / "vaultit_customers.csv"
TRANSACTIONS_FILE = BASE_DIR / "vaultit_transactions.csv"

PROJECT_ROOT = BASE_DIR.parent
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3B57"
BLUE = "#4C72B0"
LIGHT_BLUE = "#A9C6E6"
PALE_BLUE = "#E8F0F7"
GREY = "#666666"



customers = pd.read_csv(CUSTOMERS_FILE)
transactions = pd.read_csv(TRANSACTIONS_FILE)

transaction_dates = pd.to_datetime(
    transactions["transaction_timestamp"], errors="coerce"
)
transaction_amounts = pd.to_numeric(
    transactions["transaction_amount"], errors="coerce"
)

valid_dates = transaction_dates.dropna()
valid_monetary = pd.to_numeric(
    customers["rfm_monetary"], errors="coerce"
).dropna()



# ============================================================
# TABLE 4.1 — DATASET VALIDATION SUMMARY
# ============================================================

total_customers = len(customers)
total_transactions = len(transactions)

if valid_dates.empty:
    observation_period = "No valid transaction dates"
else:
    observation_period = (
        f"{valid_dates.min().strftime('%Y-%m-%d')} to "
        f"{valid_dates.max().strftime('%Y-%m-%d')}"
    )


average_transactions_per_customer = total_transactions / total_customers

monetary_mean = valid_monetary.mean()
monetary_median = valid_monetary.median()
mean_median_ratio = (
    monetary_mean / monetary_median if monetary_median != 0 else np.nan
)


top_10_count = int(len(valid_monetary) * 0.10)

total_monetary_value = valid_monetary.sum()

top_10_share = (
    valid_monetary.nlargest(top_10_count).sum()
    / total_monetary_value * 100
)



churn_rate = customers["churn_indicator_lagged"].mean() * 100


missing_cells = int(customers.isna().sum().sum() + transactions.isna().sum().sum())
total_cells = int(customers.size + transactions.size)
missing_cell_pct = missing_cells / total_cells * 100 if total_cells else 0.0


duplicate_customer_ids = (
    int(customers["customer_id"].duplicated().sum())
)
duplicate_transaction_ids = (
    int(transactions["transaction_id"].duplicated().sum())
)
unmatched_customer_references = int(
    (~transactions["customer_id"].isin(customers["customer_id"])).sum()
)
invalid_amounts = int(
    (transaction_amounts.isna() | (transaction_amounts <= 0)).sum()
)
invalid_timestamps = int(transaction_dates.isna().sum())
transactions_outside_2025 = int(
    (
            transaction_dates.notna()
            & (
                    (transaction_dates < pd.Timestamp("2025-01-01"))
                    | (transaction_dates >= pd.Timestamp("2025-12-31"))
            )
    ).sum()
)

validation_rows = [
    ["Total customers", f"{total_customers:,}"],
    ["Total transactions", f"{total_transactions:,}"],
    ["Transaction observation period", observation_period],
    ["Average transactions per customer", f"{average_transactions_per_customer:.2f}"],
    ["Monetary mean-to-median ratio", f"{mean_median_ratio:.2f}"],
    ["Top 10% share of total monetary value", f"{top_10_share:.2f}%"],
    ["Recency-based churn indicator rate", f"{churn_rate:.2f}%"],

]

fig, ax = plt.subplots(figsize=(12, 8.2))
ax.axis("off")
fig.suptitle(
    "Table 4.1: VaultIt Dataset Validation Summary",
    fontsize=16,
    fontweight="bold",
    y=0.98,
)
table = ax.table(
    cellText=validation_rows,
    colLabels=["Measure", "Result"],
    colWidths=[0.68, 0.32],
    cellLoc="left",
    colLoc="center",
    bbox=[0.01, 0.01, 0.98, 0.92],
)
table.auto_set_font_size(False)
table.set_fontsize(9.5)

for (row, col), cell in table.get_celld().items():
    cell.set_edgecolor("white")
    cell.set_linewidth(0.8)
    cell.PAD = 0.045
    if row == 0:
        cell.set_facecolor(NAVY)
        cell.get_text().set_color("white")
        cell.get_text().set_fontweight("bold")
        cell.get_text().set_ha("center")
    else:
        cell.set_facecolor(PALE_BLUE if row % 2 == 1 else "white")
        cell.get_text().set_ha("left" if col == 0 else "right")

fig.savefig(
    TABLES_DIR / "table_4_1_validation.png",
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)
plt.close(fig)


# ============================================================
# FIGURES
# ============================================================

def save_figure(fig, filename):
    destination = FIGURES_DIR / filename
    fig.savefig(destination, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {destination}")




# ============================================================
# FIGURE 4.1 — CUSTOMER DISTRIBUTION BY COUNTRY
# ============================================================

country_pct = (
    customers["country"]
    .value_counts(normalize=True)
    .sort_values(ascending=True) * 100
)

fig, ax = plt.subplots(figsize=(8.5, 5.6))
bars = ax.barh(country_pct.index, country_pct.values, color=BLUE)

for bar, pct in zip(bars, country_pct.values):
    ax.text(
        bar.get_width() + country_pct.max() * 0.015,
        bar.get_y() + bar.get_height() / 2,
        f"{pct:.2f}%",
        va="center", fontsize=9.5
    )

ax.set_title(
    "Figure 4.1: Customer Distribution by Country",
    fontsize=13, fontweight="bold"
)
ax.set_xlabel("Share of Customers (%)")
ax.set_ylabel("Country")
ax.set_xlim(0, country_pct.max() * 1.18)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
fig.tight_layout()
save_figure(fig, "figure_4_1.png")


# ============================================================
# FIGURE 4.2 — DISTRIBUTIONS OF FREQUENCY AND MONETARY VALUE
# ============================================================

frequency = pd.to_numeric(
    customers["rfm_frequency"], errors="coerce"
).dropna()

frequency_mean = frequency.mean()
frequency_median = frequency.median()

monetary = valid_monetary
monetary_mean = monetary.mean()
monetary_median = monetary.median()
monetary_skewness = monetary.skew()

fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

# Transaction frequency
ax = axes[0]
ax.hist(
    frequency, bins=35, color=BLUE,
    edgecolor="white", alpha=0.9
)
ax.axvline(
    frequency_mean, color=NAVY, linestyle="--", linewidth=2,
    label=f"Mean: {frequency_mean:.2f}"
)
ax.axvline(
    frequency_median, color=GREY, linestyle=":", linewidth=2,
    label=f"Median: {frequency_median:.2f}"
)
ax.set_title("(a) Annual transaction frequency", fontsize=11)
ax.set_xlabel("Transactions per Customer in 2025")
ax.set_ylabel("Number of Customers")
ax.legend(frameon=False, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

# Monetary value
ax = axes[1]
ax.hist(
    monetary, bins=40, color=LIGHT_BLUE,
    edgecolor="white", alpha=0.9
)
ax.axvline(
    monetary_mean, color=NAVY, linestyle="--", linewidth=2,
    label=f"Mean: {monetary_mean:,.2f}"
)
ax.axvline(
    monetary_median, color=GREY, linestyle=":", linewidth=2,
    label=f"Median: {monetary_median:,.2f}"
)
ax.set_title("(b) Total monetary value", fontsize=11)
ax.set_xlabel("Total Monetary Value per Customer")
ax.set_ylabel("Number of Customers")
ax.legend(frameon=False, fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.suptitle(
    "Figure 4.2: Distributions of Transaction Frequency and Monetary Value",
    fontsize=13, fontweight="bold"
)
fig.tight_layout(rect=[0, 0, 1, 0.92])
save_figure(fig, "figure_4_2.png")


# ============================================================
# FIGURE 4.3 — DISTRIBUTION OF CUSTOMER RECENCY
# ============================================================

recency = pd.to_numeric(
    customers["rfm_recency"], errors="coerce"
).dropna()

recency_percentile = recency.quantile(0.70)

fig, ax = plt.subplots(figsize=(8.2, 5.3))
ax.hist(
    recency, bins=35, color=LIGHT_BLUE,
    edgecolor="white", alpha=0.95
)
ax.axvline(
    recency_percentile, color=NAVY, linestyle="--", linewidth=2,
    label=f"70th percentile: {recency_percentile:.0f} days"
)
ax.set_title(
    "Figure 4.3: Distribution of Customer Recency",
    fontsize=13, fontweight="bold"
)
ax.set_xlabel("Days Since Last Transaction")
ax.set_ylabel("Number of Customers")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
fig.tight_layout()
save_figure(fig, "figure_4_3.png")


# ============================================================
# FIGURE 4.4 — CORRELATION BETWEEN RFM MEASURES
# ============================================================

rfm_columns = [
    "rfm_recency", "rfm_frequency", "rfm_monetary"
]

rfm_data = customers[rfm_columns].apply(
    pd.to_numeric, errors="coerce"
)
corr = rfm_data.corr(method="pearson")
labels = ["Recency", "Frequency", "Monetary"]

fig, ax = plt.subplots(figsize=(6.5, 5.5))
image = ax.imshow(corr.values, cmap="Blues", vmin=-1, vmax=1)

ax.set_xticks(range(3), labels=labels)
ax.set_yticks(range(3), labels=labels)
ax.tick_params(axis="x", rotation=20)

for row in range(3):
    for col in range(3):
        value = corr.iloc[row, col]
        text_colour = "white" if abs(value) >= 0.55 else "black"

        ax.text(
            col, row, f"{value:.2f}",
            ha="center", va="center",
            color=text_colour, fontsize=11, fontweight="bold"
        )

fig.colorbar(
    image, ax=ax, fraction=0.046, pad=0.04,
    label="Pearson correlation"
)
ax.set_title(
    "Figure 4.4: Correlation Between RFM Measures",
    fontsize=13, fontweight="bold", pad=12
)
fig.tight_layout()
save_figure(fig, "figure_4_4.png")



# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 72)
print("CHAPTER 4.1 — DATASET VALIDATION AND EXPLORATORY ANALYSIS")
print("=" * 72)
print(f"Customers: {total_customers:,}")
print(f"Transactions: {total_transactions:,}")
print(f"Customer attributes: {customers.shape[1]}")
print(f"Transaction attributes: {transactions.shape[1]}")
print(f"Transaction observation period: {observation_period}")
print(f"Average transactions per customer: {average_transactions_per_customer:.2f}")
print(f"Monetary mean-to-median ratio: {mean_median_ratio:.2f}")
print(f"Top 10% share of monetary value: {top_10_share:.2f}%")
print(f"Monetary-value skewness: {monetary_skewness:.3f}")
print("\nCountry distribution (%):")
print((customers["country"].value_counts(normalize=True) * 100).sort_values(ascending=False).round(2))
print("\nCorrelation matrix for RFM measures:")
print(corr.round(3))
print("\nValidation checks:")
print(f"Missing cells: {missing_cells:,}")
print(f"Duplicate customer IDs (extra occurrences): {duplicate_customer_ids:,}")
print(f"Duplicate transaction IDs (extra occurrences): {duplicate_transaction_ids:,}")
print(f"Unmatched customer references: {unmatched_customer_references:,}")
print(f"Invalid transaction amounts: {invalid_amounts:,}")
print(f"Invalid transaction timestamps: {invalid_timestamps:,}")
print(f"Transactions outside 2025: {transactions_outside_2025:,}")
print(f"\nTable saved to: {TABLES_DIR / 'table_4_1_validation.png'}")
print(f"Figures saved to: {FIGURES_DIR}")
print("Chapter 4.1 outputs completed.")
