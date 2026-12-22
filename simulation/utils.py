import numpy as np
from random_variate_generator import RandomVariateGenerator

def max_decimal_digits(arr):
    s_arr = arr.astype(str)
    s_arr = np.char.rstrip(s_arr, '0')
    dots = np.char.find(s_arr, '.')
    lengths = np.char.str_len(s_arr)
    decimal_counts = np.where(dots != -1, lengths - dots - 1, 0)
    return np.max(decimal_counts)

def generate_lookup_table(values, probabilities):
    multiplier = max_decimal_digits(np.array(probabilities))
    repeats = (np.array(probabilities) *  ((10 ** multiplier))).astype(int)
    look_up_table = np.repeat(values, repeats=repeats)
    return look_up_table

def generate_discrete_variates(values, generator = RandomVariateGenerator, count = 1, probabilities: list = None) -> list:
    if probabilities is not None and not np.isclose(sum(probabilities), 1.0):
        raise ValueError("Probabilities must sum to 1.")
    if probabilities is None:
        probabilities = np.full(len(values), 1 / len(values))
    if not np.isclose(sum(probabilities), 1.0):
        raise ValueError("Probabilities must sum to 1.")
    look_up_table = generate_lookup_table(values, probabilities)
    results = [0] * count
    for i in range(count):
        index = int(generator.uniform() * len(look_up_table))
        results[i] = int(look_up_table[index])
    return results

def get_num_days_in_month(month: int) -> int:
    if month in [1, 3, 5, 7, 8, 10, 12]:
        return 31
    elif month in [4, 6, 9, 11]:
        return 30
    elif month == 2:
        return 28  # Ignoring leap years for simplicity
    else:
        raise ValueError("Invalid month")
