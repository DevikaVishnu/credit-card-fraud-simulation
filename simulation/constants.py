"""Every setting for the pipeline. Data settings can be overridden with environment variables."""
import os
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
GRAPHICS_DIR = Path(__file__).parent.parent / "graphics"

# Input simulation (generate_data.py)
DATA_SEED = int(os.environ.get("DATA_SEED", 50))
NUM_CUSTOMERS = int(os.environ.get("NUM_CUSTOMERS", 5))
NUM_TRANSACTIONS = int(os.environ.get("NUM_TRANSACTIONS", 1000))
FRAUD_MEAN = float(os.environ.get("FRAUD_MEAN", 140))
FRAUD_STANDARD_DEVIATION = float(os.environ.get("FRAUD_SD", 15))
FRAUD_PERCENT_BETWEEN_1_AND_4 = float(os.environ.get("FRAUD_RATE_NIGHT", 0.2))     # 0.113 in the Kaggle data
FRAUD_PERCENT_NOT_BETWEEN_1_AND_4 = float(os.environ.get("FRAUD_RATE_DAY", 0.1))   # 0.0245 in the Kaggle data

# Classifier (classifier.py)
POLICY_K = 10   # chosen screening cutoff

# Experiments (experiments.py)
K_VALUES = [0.5, 2, 10, 20, 50, 100]
REVIEWERS = [1, 2, 3]
MEAN_REVIEW_TIMES = [5, 10, 15]   # minutes
BASE_REVIEW_TIME = 10             # minutes, base case
SEEDS = range(1, 11)              # run r uses seed r in every setting (common random numbers)
T_CRIT = 2.262                    # t critical value, 95% confidence, 9 degrees of freedom (10 seeds)
TARGET_P90_WAIT = 30              # service target: 90% of flagged transactions reviewed within 30 min
