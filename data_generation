import numpy as np
import pandas as pd
from faker import Faker
from datetime import datetime
import random

fake = Faker()
fake.seed_instance(126)

np.random.seed(126)  # ensures random numbers are the same each run
random.seed(126)

# List of countries and their selection probabilities based off the penetration of fintech services and population scale.
COUNTRIES = [
    "Germany",
    "Italy",
    "Spain",
    "France",
    "Netherlands",
    "Sweden",
    "Switzerland",
    "Ireland",
]

# Selection probabilities matching percentage of total adopters in decimals, shares recalculated to sum up to 100%.
country_probs = [
    0.3297,  # Germany (32.97%)
    0.1852,  # Italy (18.52%)
    0.1645,  # Spain (16.45%)
    0.1405,  # France (14.05%)
    0.0805,  # Netherlands (8.05%)
    0.0420,  # Sweden (4.20%)
    0.0351,  # Switzerland (3.51%)
    0.0225,  # Ireland (2.25%)
]

CORE_SERVICES = [
    "Online Payments",
    "P2P Transfers",
    "International Transfer"
]

TRANSACTION_CHANNELS = [
    "Mobile App",
    "Web Platform"
]

TRANSACTION_TYPES = [
    "Online Purchase",
    "P2P Send",
    "International Send"
]

PRODUCT_TRANSACTION_MAP = {
    "Online Payments": "Online Purchase",
    "P2P Transfers": "P2P Send",
    "International Transfer": "International Send"
}

# Represents percentage share of consumer digital merchant transactions.
# Eurostat E-Commerce & Household Digital Consumption Statistics
# Source: Eurostat, 2023. E-commerce Statistics: Financial & Merchant
# Category Distribution for EU Households.
MERCHANT_CATEGORIES = [
    "Retail",        # Clothing, electronics, general e-commerce
    "Food & Drink",  # Groceries, delivery apps, dining
    "Travel",        # Airlines, rail, ride-share, hotels
    "Gaming",        # Subscriptions, digital media, entertainment
    "Utilities"      # Telecom, internet, energy payments
]

MERCHANT_PROBS = [0.35, 0.25, 0.18, 0.12, 0.10]


def generate_fintech_dataset(
        num_customers=10000,
        start_date=datetime(2025, 1, 1),
        end_date=datetime(2025, 12, 31)
):
    max_recency_days = (end_date - start_date).days
    customer_data = []
    transaction_data = []
    transaction_id_counter = 1

    for i in range(num_customers):
        customer_id = i + 1


        country = np.random.choice(COUNTRIES, p=country_probs)


        selected_products = random.sample(
            CORE_SERVICES,
            k=random.randint(1, len(CORE_SERVICES))
        )


        total_monetary = 0
        transaction_timestamps = []
        all_trans_amounts = []

        merchant_category_count = {
            cat: 0 for cat in MERCHANT_CATEGORIES
        }


        expected_transactions = 120
        num_transactions = max(
            1,
            np.random.poisson(expected_transactions)
        )

        # Each customer uses a randomly selected number of merchant categories
        # between 1 and 5.
        number_of_merchant_categories = random.randint(
            1,
            len(MERCHANT_CATEGORIES)
        )

        merchant_categories_used = random.sample(
            MERCHANT_CATEGORIES,
            k=number_of_merchant_categories
        )

        # Using the original merchant category probabilities for the categories
        # available to each customer, then normalizing them to sum up to 1.
        merchant_category_weights = [
            MERCHANT_PROBS[MERCHANT_CATEGORIES.index(category)]
            for category in merchant_categories_used
        ]

        weight_total = sum(merchant_category_weights)

        merchant_category_probs = [
            weight / weight_total
            for weight in merchant_category_weights
        ]

        # Record transaction types that actually occur for this customer.
        customer_transaction_types = set()

        # Transactions are limited to the services selected for this customer.
        available_transaction_types = [
            PRODUCT_TRANSACTION_MAP[product]
            for product in selected_products
        ]

        for _ in range(num_transactions):
            transaction_timestamp = fake.date_time_between(
                start_date=start_date,
                end_date=end_date
            )

            transaction_type = random.choice(
                available_transaction_types
            )
            customer_transaction_types.add(transaction_type)

            merchant_category = np.random.choice(
                merchant_categories_used,
                p=merchant_category_probs
            )

            transaction_amount = round(
                np.random.lognormal(3, 1),
                2
            )

            total_monetary += transaction_amount
            all_trans_amounts.append(transaction_amount)
            transaction_timestamps.append(transaction_timestamp)

            merchant_category_count[merchant_category] += 1

            transaction_data.append({
                'customer_id': customer_id,
                'transaction_id': transaction_id_counter,
                'transaction_timestamp': transaction_timestamp,
                'transaction_amount': transaction_amount,
                'transaction_type': transaction_type,
                'transaction_channel_used': random.choice(
                    TRANSACTION_CHANNELS
                ),
                'merchant_category': merchant_category
            })

            transaction_id_counter += 1

        # Assign only products that have at least one matching transaction.
        products_held = [
            product
            for product, transaction_type in PRODUCT_TRANSACTION_MAP.items()
            if transaction_type in customer_transaction_types
        ]

        number_of_products_held = len(products_held)

        frequency = len(transaction_timestamps)

        if frequency > 0:
            recency = (
                end_date - max(transaction_timestamps)
            ).days
        else:
            recency = max_recency_days

        customer_data.append({
            'customer_id': customer_id,
            'country': country,
            'products_held': products_held,
            'number_of_products_held': number_of_products_held,
            'rfm_recency': recency,
            'rfm_frequency': frequency,
            'rfm_monetary': total_monetary,
            'average_transaction_amount': np.mean(all_trans_amounts),
            'max_transaction_amount': np.max(all_trans_amounts),
            'min_transaction_amount': np.min(all_trans_amounts),
            'number_of_unique_merchant_categories': sum(
                1 for count in merchant_category_count.values()
                if count > 0
            ),

        })

    return (
        pd.DataFrame(customer_data),
        pd.DataFrame(transaction_data)
    )


if __name__ == "__main__":
    customers_df, transactions_df = generate_fintech_dataset()

    customers_df["r_score"] = pd.qcut(
        customers_df["rfm_recency"].rank(method="first"),
        5,
        labels=[5, 4, 3, 2, 1]
    ).astype(int)

    customers_df["f_score"] = pd.qcut(
        customers_df["rfm_frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    customers_df["m_score"] = pd.qcut(
        customers_df["rfm_monetary"],
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    customers_df["rfm_score"] = (
        0.3 * customers_df["r_score"]
        + 0.4 * customers_df["f_score"]
        + 0.3 * customers_df["m_score"]
    )

    recency_percentile_rank = customers_df[
        "rfm_recency"
    ].rank(method="first", pct=True)

    customers_df["churn_indicator_lagged"] = (
        recency_percentile_rank >= 0.70
    ).astype(int)

    customers_df.to_csv(
        "vaultit_customers.csv",
        index=False
    )

    transactions_df.to_csv(
        "vaultit_transactions.csv",
        index=False
    )

    print("Dataset generated successfully!")
    print(f"Customers: {len(customers_df):,}")
    print(f"Transactions: {len(transactions_df):,}")
