"""Human review queue: FCFS with c reviewers. Times are in minutes."""


def minutes_since_midnight(times):
    """One-day model: keep only the time of day of each transaction."""
    return times.dt.hour * 60 + times.dt.minute + times.dt.second / 60


def simulate_queue(arrival_times, review_times, num_reviewers):
    """Each arrival goes to the reviewer who frees up soonest."""
    reviewers = [0] * num_reviewers   # time each reviewer next becomes free
    results = []
    for arrival, review_time in zip(arrival_times, review_times):
        free_reviewer = reviewers.index(min(reviewers))
        start = max(arrival, reviewers[free_reviewer])
        finish = start + review_time
        reviewers[free_reviewer] = finish
        results.append({"arrival": arrival,
                        "reviewer": free_reviewer,
                        "start": start,
                        "finish": finish,
                        "wait": start - arrival})
    return results


def results_summary(results, num_reviewers):
    """Average wait, time in system W, arrival rate, utilization, L and Lq."""
    if not results:
        return {"avg_wait": 0, "W": 0, "lambda": 0, "utilization": 0, "L": 0, "Lq": 0}
    waits = [job["wait"] for job in results]
    times_in_system = [job["finish"] - job["arrival"] for job in results]
    review_times = [job["finish"] - job["start"] for job in results]
    end_time = max(job["finish"] for job in results)
    n = len(results)
    return {"avg_wait": sum(waits) / n,
            "W": sum(times_in_system) / n,
            "lambda": n / end_time,
            "utilization": sum(review_times) / (num_reviewers * end_time),
            "L": sum(times_in_system) / end_time,
            "Lq": sum(waits) / end_time}


def n_of_t(results):
    """N(t), the number in the system: +1 at each arrival, -1 at each finish (departures first at ties)."""
    events = sorted([(job["arrival"], 1) for job in results] + [(job["finish"], -1) for job in results])
    times, counts, n = [0], [0], 0
    for t, change in events:
        n += change
        times.append(t)
        counts.append(n)
    return times, counts


if __name__ == "__main__":
    # Small check: 4 jobs, 5-minute reviews, 2 reviewers
    results = simulate_queue([0, 1, 2, 10], [5, 5, 5, 5], num_reviewers=2)
    for job in results:
        print(job)
    print(results_summary(results, 2))
