"""Chapter 4.2: Baseline segmentation results.

Input: data_generation/vaultit_customers.csv

Outputs:
    outputs/figures/figure_4_5.png  (country)
    outputs/figures/figure_4_6.png  (product portfolio)

"""

from pathlib import Path
import ast

import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
CUSTOMERS_FILE = BASE_DIR / "vaultit_customers.csv"
PROJECT_ROOT = BASE_DIR.parent
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3B57"
BLUE = "#4C72B0"
LIGHT_BLUE = "#A9C6E6"
GREY = "#666666"
AGE_ORDER = ["Gen Z", "Millennials", "Others"]
GENDER_ORDER = ["Male", "Female"]
AGE_COLORS = [LIGHT_BLUE, BLUE, NAVY]
GENDER_COLORS = [NAVY, LIGHT_BLUE]


# ============================================================
# CUSTOMER DATA
# ============================================================

customers = pd.read_csv(CUSTOMERS_FILE)

required_columns = [
    "country",
    "products_held",
    "rfm_recency",
    "rfm_frequency",
    "rfm_monetary",
    "churn_indicator_lagged",
]

missing_columns = [
    column for column in required_columns
    if column not in customers.columns
]

if missing_columns:
    raise ValueError(f"Missing required customer columns: {missing_columns}")


def parse_products(value):
    if pd.isna(value):
        return []

    if isinstance(value, list):
        return value

    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return [str(value)]

    if isinstance(parsed, (list, tuple, set)):
        return [str(product) for product in parsed]

    return [str(parsed)]


customers["products_held_list"] = customers["products_held"].apply(
    parse_products
)

customers["product_portfolio"] = customers["products_held_list"].apply(
    lambda products: " + ".join(sorted(products))
    if products else "No recorded product"
)

# ============================================================
# SUMMARY
# ============================================================

def summarise_groups(data, grouping_column):
    summary = (
        data.groupby(grouping_column, dropna=False)
        .agg(
            customers=("rfm_frequency", "size"),
            mean_recency=("rfm_recency", "mean"),
            mean_frequency=("rfm_frequency", "mean"),
            mean_monetary=("rfm_monetary", "mean"),
            indicator_share=("churn_indicator_lagged", "mean"),
        )
    )
    summary["customer_share_pct"] = summary["customers"] / len(data) * 100
    summary["indicator_share_pct"] = summary["indicator_share"] * 100
    summary = summary.drop(columns=["indicator_share"])
    summary.index = summary.index.map(lambda value: "Missing" if pd.isna(value) else str(value))
    return summary


country_summary = summarise_groups(
    customers, "country"
).sort_index()

portfolio_summary = summarise_groups(
    customers, "product_portfolio"
).sort_index()


# ============================================================
# CHART SETTINGS
# ============================================================

METRICS = [
    ("mean_recency", "Mean customer\nrecency", "Days since last transaction", "{:.2f}"),
    ("mean_frequency", "Mean annual transaction\nfrequency", "Transactions per customer", "{:.2f}"),
    ("mean_monetary", "Mean total monetary\nvalue", "Monetary units per customer", "{:,.2f}"),
    ("indicator_share_pct", "Recency-based indicator", "Customers flagged (%)", "{:.2f}%"),
]


def add_value_labels(ax, bars, values, value_format, offset):
    for bar, value in zip(bars, values):
        if pd.notna(value):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + offset,
                value_format.format(value),
                ha="center",
                va="bottom",
                fontsize=8.5,
            )


def create_vertical_figure(summary, group_order, colors, title, filename, figsize):

    portfolio_display_names = {
        "International Transfer": "Intl only",
        "Online Payments": "Online only",
        "P2P Transfers": "P2P only",
        "International Transfer + Online Payments": "Intl + Online",
        "International Transfer + P2P Transfers": "Intl + P2P",
        "Online Payments + P2P Transfers": "Online + P2P",
        "International Transfer + Online Payments + P2P Transfers": "All three",
    }

    plot_summary = summary.reindex(group_order)

    labels = [
        portfolio_display_names.get(str(group), str(group))
        for group in plot_summary.index
    ]

    fig, axes = plt.subplots(2, 2, figsize=(18, 11))

    for ax, (column, panel_title, xlabel, value_format) in zip(
        axes.flat, METRICS
    ):
        values = pd.to_numeric(
            plot_summary[column], errors="coerce"
        )

        valid = values.notna()
        valid_values = values[valid]
        valid_labels = [
            label for label, keep in zip(labels, valid)
            if keep
        ]

        positions = list(range(len(valid_values)))

        minimum = float(valid_values.min())
        maximum = float(valid_values.max())
        value_range = maximum - minimum

        padding = (
            value_range * 0.20
            if value_range > 0
            else max(abs(maximum) * 0.02, 0.1)
        )

        ax.scatter(
            valid_values,
            positions,
            s=65,
            color=BLUE,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

        for position, value in zip(positions, valid_values):
            ax.text(
                value + padding * 0.06,
                position,
                value_format.format(value),
                va="center",
                fontsize=8.5,
            )

        ax.set_yticks(positions, valid_labels, fontsize=9)
        ax.set_xlim(
            minimum - padding * 0.3,
            maximum + padding * 2.8,
        )

        ax.set_xlabel(xlabel, fontsize=9)
        ax.set_title(
            panel_title.replace("\n", " "),
            fontsize=11,
            fontweight="bold",
            pad=10,
        )

        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle(
        title,
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    fig.text(
        0.5,
        0.015,
        "Intl = International Transfer  |  "
        "Online = Online Payments  |  P2P = P2P Transfers",
        ha="center",
        fontsize=9,
        color=GREY,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 0.93], h_pad=3, w_pad=3)

    destination = FIGURES_DIR / filename

    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)
    print(f"Saved: {destination}")
    return destination




def create_country_figure(summary, title, filename):
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    axes = axes.flatten()

    for ax, (column, panel_title, xlabel, value_format) in zip(axes, METRICS):
        plot_summary = summary.sort_values(
            by=column,
            ascending=False
        ).copy()

        values = plot_summary[column].astype(float).tolist()
        countries = plot_summary.index.tolist()
        positions = list(range(len(countries)))

        labels = [
            f"{country} (n={int(plot_summary.loc[country, 'customers']):,})"
            for country in countries
        ]

        ax.plot(
            values,
            positions,
            color=LIGHT_BLUE,
            linewidth=1.8,
            zorder=2,
        )

        ax.scatter(
            values,
            positions,
            s=48,
            color=BLUE,
            edgecolors="white",
            linewidths=0.8,
            zorder=3,
        )

        minimum = min(values)
        maximum = max(values)
        value_range = maximum - minimum

        padding = value_range * 0.15 if value_range > 0 else max(abs(maximum) * 0.01, 1)
        label_offset = value_range * 0.025 if value_range > 0 else padding * 0.1

        for position, value in zip(positions, values):
            ax.text(
                value + label_offset,
                position,
                value_format.format(value),
                va="center",
                ha="left",
                fontsize=8.5,
            )

        ax.set_yticks(positions, labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(
            minimum - padding,
            maximum + padding * 2.8,
        )

        ax.set_title(
            panel_title.replace("\n", " "),
            fontsize=10.5,
            fontweight="bold",
            pad=12,
        )
        ax.set_xlabel(xlabel, fontsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)

    fig.suptitle(
        title,
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(
        left=0.15,
        right=0.99,
        top=0.88,
        bottom=0.10,
        wspace=0.65,
    )

    destination = FIGURES_DIR / filename
    fig.savefig(
        destination,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)
    print(f"Saved: {destination}")
    return destination



# ============================================================
# FIGURE 4.5 — COUNTRY
# ============================================================

figure_country = create_country_figure(
    country_summary,
    "Figure 4.5: Baseline Behavioural Indicators by Country",
    "figure_4_5.png",
)


# ============================================================
# FIGURE 4.6 — PRODUCT PORTFOLIO
# ============================================================

portfolio_order = portfolio_summary.index.tolist()
portfolio_colors = [BLUE] * len(portfolio_order)

figure_portfolio = create_vertical_figure(
    portfolio_summary,
    portfolio_order,
    portfolio_colors,
    "Figure 4.6: Baseline Behavioural Indicators by Product Portfolio",
    "figure_4_6.png",
    (22, 6),
)


# ============================================================
# SUMMARY
# ============================================================

columns_to_print = [
    "customers",
    "customer_share_pct",
    "mean_recency",
    "mean_frequency",
    "mean_monetary",
    "indicator_share_pct",
]

print("\n" + "=" * 78)
print("CHAPTER 4.2 — BASELINE SEGMENTATION RESULTS")
print("=" * 78)
print(f"Customers analysed: {len(customers):,}")

for label, summary in [
    ("COUNTRY SUMMARY", country_summary),
    ("PRODUCT-PORTFOLIO SUMMARY", portfolio_summary),
]:
    print(f"\n{label}")
    print(summary[columns_to_print].round(2).to_string())


def print_group_ranges(summary, grouping_label):
    print(f"\n{grouping_label} RANGES")

    for column, label, suffix in [
        ("mean_recency", "Mean customer recency", " days"),
        ("mean_frequency", "Mean annual transaction frequency", ""),
        ("mean_monetary", "Mean total monetary value", ""),
        ("indicator_share_pct", "Recency-based indicator share", "%"),
    ]:
        lowest_group = summary[column].idxmin()
        highest_group = summary[column].idxmax()

        lowest_value = summary.loc[lowest_group, column]
        highest_value = summary.loc[highest_group, column]

        print(
            f"{label}: {lowest_value:.2f}{suffix} ({lowest_group}) to "
            f"{highest_value:.2f}{suffix} ({highest_group})"
        )


print_group_ranges(country_summary, "COUNTRY")
print_group_ranges(portfolio_summary, "PRODUCT-PORTFOLIO")


print("\nFIGURES SAVED")
print(f"Country:           {figure_country}")
print(f"Product portfolio: {figure_portfolio}")

print("\nChapter 4.2 analysis completed.")