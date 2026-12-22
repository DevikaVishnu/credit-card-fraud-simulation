"""Experiment: which screening cutoff k and how many reviewers balance
fraud losses, false declines and customer waiting time?

Full factorial over K_VALUES x REVIEWERS x MEAN_REVIEW_TIMES, 10 seeds per setting,
mean and 95% CI (t-distribution). Run r uses seed r in every setting (common random numbers).

Writes to data/:
  experiment_classifier.csv     one row per k (fixed dataset, no randomness)
  experiment_queue_runs.csv     one row per (k, review time, reviewers, seed)
  experiment_queue_summary.csv  mean and CI half-width per setting
  experiment_policy_table.csv   every k x reviewers option at the base review time
  experiment_staffing.csv       fewest reviewers meeting the wait target, per review time (k = POLICY_K)
"""
import pandas as pd

from classifier import classify, load_data, score
from constants import *
from random_variate_generator import RandomVariateGenerator
from review_queue import minutes_since_midnight, results_summary, simulate_queue


def flagged_arrivals(transactions, flagged):
    """Arrival times (minutes since midnight) of the flagged transactions, in order."""
    return sorted(minutes_since_midnight(transactions["transaction_time"])[flagged == 1].tolist())


def run_queue(arrivals, mean_review, num_reviewers, seed):
    """One replication: random exponential review times, then the FCFS queue."""
    urv = RandomVariateGenerator(seed)
    review_times = [urv.exponential(rate=1 / mean_review) for _ in arrivals]
    return simulate_queue(arrivals, review_times, num_reviewers)


def run_experiments(people, transactions):
    classifier_rows, queue_rows = [], []
    for k in K_VALUES:
        flagged = classify(transactions, people, k)
        classifier_rows.append({"k": k, **score(transactions, flagged)})

        arrivals = flagged_arrivals(transactions, flagged)
        for mean_review in MEAN_REVIEW_TIMES:
            for c in REVIEWERS:
                for seed in SEEDS:
                    results = run_queue(arrivals, mean_review, c, seed)
                    waits = pd.Series([job["wait"] for job in results])
                    summary = results_summary(results, c)
                    summary.update({"k": k, "mean_review_time": mean_review, "num_reviewers": c, "seed": seed,
                                    "p90_wait": waits.quantile(0.9), "max_wait": waits.max()})
                    queue_rows.append(summary)
    return pd.DataFrame(classifier_rows), pd.DataFrame(queue_rows)


def summarize(queue_runs):
    """Mean and 95% CI half-width over the seeds, for each setting."""
    metrics = ["avg_wait", "p90_wait", "max_wait", "W", "utilization", "L", "Lq"]
    grouped = queue_runs.groupby(["k", "mean_review_time", "num_reviewers"])[metrics]
    ci_half_widths = T_CRIT * grouped.std() / len(SEEDS) ** 0.5
    return grouped.mean().join(ci_half_widths.add_suffix("_ci"))


def policy_table(classifier, queue_summary):
    """Every cutoff x staffing option at the base review time, with the outcomes the bank cares about."""
    base = queue_summary.reset_index()
    base = base[base["mean_review_time"] == BASE_REVIEW_TIME]
    policy = base.merge(classifier[["k", "fraud_loss", "false_alarms", "missed"]], on="k")
    policy["avg_wait (95% CI)"] = [f"{m:.1f} ± {c:.1f}" for m, c in zip(policy["avg_wait"], policy["avg_wait_ci"])]
    policy["meets_target"] = policy["p90_wait"] <= TARGET_P90_WAIT
    return policy[["k", "num_reviewers", "fraud_loss", "false_alarms", "missed",
                   "avg_wait (95% CI)", "p90_wait", "utilization", "meets_target"]].round(2)


def staffing_table(queue_summary):
    """Fewest reviewers meeting the 90th-percentile wait target, for each mean review time (k = POLICY_K)."""
    summary = queue_summary.reset_index()
    rows = []
    for rt in MEAN_REVIEW_TIMES:
        options = summary[(summary["k"] == POLICY_K) & (summary["mean_review_time"] == rt)
                          & (summary["p90_wait"] <= TARGET_P90_WAIT)]
        best = options.sort_values("num_reviewers").iloc[0]
        rows.append({"mean_review_time": rt, "reviewers_needed": int(best["num_reviewers"]),
                     "avg_wait (95% CI)": f"{best['avg_wait']:.1f} ± {best['avg_wait_ci']:.1f}",
                     "p90_wait": round(best["p90_wait"], 1), "utilization": round(best["utilization"], 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    people, transactions = load_data()
    classifier, queue_runs = run_experiments(people, transactions)
    queue_summary = summarize(queue_runs)

    classifier.to_csv(DATA_DIR / "experiment_classifier.csv", index=False)
    queue_runs.to_csv(DATA_DIR / "experiment_queue_runs.csv", index=False)
    queue_summary.to_csv(DATA_DIR / "experiment_queue_summary.csv")
    policy_table(classifier, queue_summary).to_csv(DATA_DIR / "experiment_policy_table.csv", index=False)
    staffing = staffing_table(queue_summary)
    staffing.to_csv(DATA_DIR / "experiment_staffing.csv", index=False)

    print(classifier.round(3).to_string(index=False))
    print()
    print(staffing.to_string(index=False))
