"""Generate one day of customers and transactions.

Writes data/people_data.csv and data/transaction_table.csv.
The Kaggle data is used only for the hourly shape of transaction volume.
"""
from datetime import datetime

import pandas as pd

from constants import *
from random_variate_generator import RandomVariateGenerator
from utils import generate_discrete_variates, get_num_days_in_month

VOLUME_BLOCKS = [0, 6, 9, 14, 17, 21, 24]   # hour blocks with roughly constant volume


def hourly_block_weights(kaggle):
    """Share of daily transactions in each hour block (mean hourly count x block width)."""
    hour_counts = kaggle.groupby("transaction_hour")["is_fraud"].count().reindex(range(24), fill_value=0)
    areas = [hour_counts.loc[start:end - 1].mean() * (end - start)
             for start, end in zip(VOLUME_BLOCKS, VOLUME_BLOCKS[1:])]
    total = 0
    for area in areas:
        total += area
    return [area / total for area in areas]


def transaction_times(urv, weights, count):
    """Draw transaction times. Only the time of day is used later; the date draws are kept
    so the random stream (and every result) stays the same."""
    times = []
    for _ in range(count):
        month = urv.uniform_int(1, 13)
        day = urv.uniform_int(1, get_num_days_in_month(month) + 1)
        minute, second = urv.uniform_int(0, 60, size=2)

        # Pick an hour block with probability = its weight, then a uniform hour inside it
        u = urv.uniform()
        block = 0
        while block < len(weights) - 1 and u >= sum(weights[:block + 1]):
            block += 1
        hour = int(urv.uniform_int(VOLUME_BLOCKS[block], VOLUME_BLOCKS[block + 1]))

        times.append(datetime(2025, month, day, hour, minute, second))
    return times


def generate(seed=DATA_SEED):
    urv = RandomVariateGenerator(seed)
    kaggle = pd.read_csv(DATA_DIR / "credit_card_fraud_detection_2026.csv")
    weights = hourly_block_weights(kaggle)

    people = pd.DataFrame({
        "customer_id": range(1, NUM_CUSTOMERS + 1),
        "average_amount_per_transaction": [round(urv.log_normal(mean=50, stddev=20), 2) for _ in range(NUM_CUSTOMERS)],
        "standard_deviation_amount_per_transaction": [round(urv.log_normal(mean=25, stddev=5), 2) for _ in range(NUM_CUSTOMERS)],
    })

    transactions = pd.DataFrame({
        "customer_id": generate_discrete_variates(values=range(1, NUM_CUSTOMERS + 1), count=NUM_TRANSACTIONS, generator=urv),
        "transaction_time": sorted(transaction_times(urv, weights, NUM_TRANSACTIONS)),
    })

    # Fraud is more likely between 1 and 4 a.m.
    transactions["is_fraud"] = [
        int(urv.uniform() < (FRAUD_PERCENT_BETWEEN_1_AND_4 if 1 <= t.hour <= 4 else FRAUD_PERCENT_NOT_BETWEEN_1_AND_4))
        for t in transactions["transaction_time"]
    ]
    transactions["transaction_id"] = range(1, len(transactions) + 1)

    # Amounts: log-normal, from the fraud distribution or the customer's own spending
    customer = people.set_index("customer_id")
    amounts = []
    for customer_id, is_fraud in zip(transactions["customer_id"], transactions["is_fraud"]):
        if is_fraud:
            mean, sd = FRAUD_MEAN, FRAUD_STANDARD_DEVIATION
        else:
            mean = customer.at[customer_id, "average_amount_per_transaction"]
            sd = customer.at[customer_id, "standard_deviation_amount_per_transaction"]
        amount = round(urv.log_normal(mean, sd), 2)
        while amount <= 0:   # a tiny amount can round to 0.00; redraw
            amount = round(urv.log_normal(mean, sd), 2)
        amounts.append(amount)
    transactions["amount"] = amounts

    return people, transactions


if __name__ == "__main__":
    people, transactions = generate()
    people.to_csv(DATA_DIR / "people_data.csv", index=False)
    transactions.to_csv(DATA_DIR / "transaction_table.csv", index=False)
    print(f"{len(transactions)} transactions, {transactions['is_fraud'].sum()} fraud")
