"""
Experiment: which screening cutoff (k) and how many reviewers balance
fraud losses, false declines, and customer waiting time?

Factors (full factorial):
  k                 classifier cutoff (screening rule)
  num_reviewers     review capacity
  mean_review_time  review speed (robustness check)
Replications: 10 seeds per setting -> mean and 95% CI (t-distribution).
Common random numbers: seed s gives the same random stream in every setting.

Outputs (in data/):
  experiment_classifier.csv     one row per k (fixed dataset -> no randomness)
  experiment_queue_runs.csv     one row per (k, review time, reviewers, seed)
  experiment_queue_summary.csv  mean and CI half-width per setting
"""
import pandas as pd
from FraudProb import dfTT, is_flagged
from random_variate_generator import RandomVariateGenerator
from review_queue import simulate_queue, results_summary, DATA_DIR

K_VALUES = [0.5, 2, 10, 20, 50, 100]
REVIEWERS = [1, 2, 3]
MEAN_REVIEW_TIMES = [5, 10, 15]   # minutes
SEEDS = range(1, 11)
T_CRIT = 2.262   # t critical value, 95% confidence, 9 degrees of freedom (10 seeds)

# Arrival time of every transaction in minutes since midnight (one-day model)
times = pd.to_datetime(dfTT["transaction_time"])
minutes = times.dt.hour * 60 + times.dt.minute + times.dt.second / 60

classifier_rows = []
queue_rows = []
for k in K_VALUES:
    # Classifier: fixed dataset, so one result per k (no randomness)
    flagged = pd.Series([is_flagged(i, k) for i in range(len(dfTT))])
    caught = (flagged & dfTT["is_fraud"]).sum()
    classifier_rows.append({"k": k,
                            "flagged": flagged.sum(),
                            "caught": caught,
                            "false_alarms": flagged.sum() - caught,
                            "missed": dfTT["is_fraud"].sum() - caught,
                            "fraud_loss": dfTT["amount"][(flagged == 0) & (dfTT["is_fraud"] == 1)].sum(),
                            "recall": caught / dfTT["is_fraud"].sum(),
                            "precision": caught / flagged.sum()})

    # Queue: flagged transactions arrive for review; random review times per seed
    arrivals = sorted(minutes[flagged == 1].tolist())
    for mean_review in MEAN_REVIEW_TIMES:
        for c in REVIEWERS:
            for seed in SEEDS:
                urv = RandomVariateGenerator(seed)
                review_times = [urv.exponential(rate=1/mean_review) for _ in arrivals]
                results = simulate_queue(arrivals, review_times, c)
                waits = pd.Series([job["wait"] for job in results])

                summary = results_summary(results, c)
                summary.update({"k": k, "mean_review_time": mean_review, "num_reviewers": c, "seed": seed,
                                "p90_wait": waits.quantile(0.9), "max_wait": waits.max()})
                queue_rows.append(summary)

classifier_df = pd.DataFrame(classifier_rows)
queue_df = pd.DataFrame(queue_rows)

# Mean and 95% CI half-width over the seeds, for each (k, review time, reviewers) setting
metrics = ["avg_wait", "p90_wait", "max_wait", "W", "utilization", "L", "Lq"]
grouped = queue_df.groupby(["k", "mean_review_time", "num_reviewers"])[metrics]
means = grouped.mean()
ci_half_widths = T_CRIT * grouped.std() / len(SEEDS) ** 0.5
queue_table = means.join(ci_half_widths.add_suffix("_ci"))

if __name__ == "__main__":
    classifier_df.to_csv(DATA_DIR / "experiment_classifier.csv", index=False)
    queue_df.to_csv(DATA_DIR / "experiment_queue_runs.csv", index=False)
    queue_table.to_csv(DATA_DIR / "experiment_queue_summary.csv")

    print(classifier_df.round(3).to_string(index=False))
    print()
    print(queue_table[["avg_wait", "avg_wait_ci", "p90_wait", "utilization", "utilization_ci"]].round(2).to_string())
