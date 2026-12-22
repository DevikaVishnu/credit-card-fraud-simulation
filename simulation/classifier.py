"""Likelihood-ratio fraud classifier.

Writes data/transaction_table_flagged.csv (flags at the chosen cutoff POLICY_K).
"""
import math

import pandas as pd

from constants import *


def load_data():
    people = pd.read_csv(DATA_DIR / "people_data.csv")
    transactions = pd.read_csv(DATA_DIR / "transaction_table.csv", parse_dates=["transaction_time"])
    return people, transactions


def lognormal_pdf(x, mean, sd):
    """Log-normal density with the given mean and standard deviation (in dollars)."""
    sigma2 = math.log(1 + sd**2 / mean**2)
    mu = math.log(mean) - sigma2 / 2
    return math.exp(-(math.log(x) - mu)**2 / (2 * sigma2)) / (x * math.sqrt(2 * math.pi * sigma2))


def likelihood_ratio(amount, customer_mean, customer_sd):
    """How much more typical the amount is of fraud than of the customer's normal spending."""
    return lognormal_pdf(amount, FRAUD_MEAN, FRAUD_STANDARD_DEVIATION) / lognormal_pdf(amount, customer_mean, customer_sd)


def classify(transactions, people, k=POLICY_K):
    """Flag (1) if ratio > k + 3, or ratio > k between 1 and 4 a.m.; else approve (0)."""
    customer = people.set_index("customer_id")
    flags = []
    for customer_id, amount, time in zip(transactions["customer_id"], transactions["amount"], transactions["transaction_time"]):
        ratio = likelihood_ratio(amount,
                                 customer.at[customer_id, "average_amount_per_transaction"],
                                 customer.at[customer_id, "standard_deviation_amount_per_transaction"])
        flags.append(int(ratio > k + 3 or (ratio > k and 1 <= time.hour <= 4)))
    return pd.Series(flags, index=transactions.index)


def score(transactions, flagged):
    """Classifier outcomes against the true fraud labels."""
    fraud = transactions["is_fraud"] == 1
    caught = (flagged.astype(bool) & fraud).sum()
    return {"flagged": flagged.sum(),
            "caught": caught,
            "false_alarms": flagged.sum() - caught,
            "missed": fraud.sum() - caught,
            "fraud_loss": transactions["amount"][(flagged == 0) & fraud].sum(),
            "recall": caught / fraud.sum(),
            "precision": caught / flagged.sum()}


if __name__ == "__main__":
    people, transactions = load_data()
    transactions["hour"] = transactions["transaction_time"].dt.hour
    transactions["flagged"] = classify(transactions, people)
    transactions.to_csv(DATA_DIR / "transaction_table_flagged.csv", index=False)

    result = score(transactions, transactions["flagged"])
    print(f"k = {POLICY_K}: caught {result['caught']} | false alarms {result['false_alarms']} | "
          f"missed {result['missed']} | recall {result['recall']:.3f} | precision {result['precision']:.3f}")
