"""Stage 1b: freeze the stratified hold-out split (created exactly once)."""
from pathlib import Path

from dsagents import load_dataset, make_holdout_split
from dsagents.split import load_split_record

DATASET = "adult"
RUN_DIR = Path(__file__).resolve().parent
SEED = 42

X, y, _ = load_dataset(DATASET)
rec = make_holdout_split(X, y, RUN_DIR, test_size=0.2, seed=SEED)  # stratified on y
print(rec["n_train"], rec["n_test"], rec["positive_rate_train"], rec["positive_rate_test"], rec["test_hash"])

# Integrity re-check (fingerprint, test hash, disjoint + covering indices); reads no labels.
load_split_record(X, y, RUN_DIR)
gap_pp = 100 * abs(rec["positive_rate_train"] - rec["positive_rate_test"])
print(f"integrity OK; positive-rate gap = {gap_pp:.3f} pp")
