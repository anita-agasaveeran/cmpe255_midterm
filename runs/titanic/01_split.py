"""Stage 1b: freeze the stratified hold-out split (created exactly once)."""
from pathlib import Path

from dsagents import load_dataset, make_holdout_split

DATASET = "titanic"
RUN_DIR = Path(__file__).resolve().parent
SEED = 42

X, y, _ = load_dataset(DATASET)
rec = make_holdout_split(X, y, RUN_DIR, test_size=0.2, seed=SEED)  # stratified on y
print(rec["n_train"], rec["n_test"], rec["positive_rate_train"], rec["positive_rate_test"], rec["test_hash"])
