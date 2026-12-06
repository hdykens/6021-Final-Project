### CLAUDE CODE WROTE ALL OF THIS CODE

"""Train every dashboard model once and save the results to a file.

The hosted dashboard (Streamlit Community Cloud) has a tight memory limit,
so instead of training there, the app loads the saved results.

Run this from the project folder whenever models.py or the data changes:

    python Dashboard/precompute.py

then commit and push Dashboard/model_results.pkl. If the file is missing,
or models.py / the data no longer match it, the app ignores the file and
trains the models itself (slower, but always correct).
"""

import hashlib
import pickle
import time
from pathlib import Path

import pandas as pd

import models

DASHBOARD = Path(__file__).resolve().parent
CLEAN_PATH = DASHBOARD.parent / "01_Kaggle_Cleaning_EDA" / "sleep_clean.csv"
RESULTS_PATH = DASHBOARD / "model_results.pkl"
MODELS_PATH = DASHBOARD / "models.py"


def fingerprint():
    """Hash of models.py and the cleaned data, ignoring line endings
    (Windows and Linux check out text files differently)."""
    h = hashlib.sha256()
    for path in [MODELS_PATH, CLEAN_PATH]:
        h.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def main():
    sleep = pd.read_csv(CLEAN_PATH)
    results = {}

    steps = [
        ("linear", models.run_linear),
        ("logistic", models.run_logistic),
        ("knn", models.run_knn),
        ("clustering", models.run_clustering),
    ]
    for key, run in steps:
        start = time.time()
        print(f"Training {key}...", flush=True)
        results[key] = run(sleep)
        print(f"  done in {time.time() - start:.0f}s", flush=True)

    results["bootstrap"] = models.run_cluster_bootstrap(results["clustering"], sleep)

    payload = {"fingerprint": fingerprint(), "results": results}
    with open(RESULTS_PATH, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_kb = RESULTS_PATH.stat().st_size / 1024
    print(f"Saved {RESULTS_PATH.name} ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
