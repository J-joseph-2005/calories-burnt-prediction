"""Run every notebook in order (about 10-15 minutes on an ordinary laptop).

Usage (from the project root, with the virtual environment active):
    python run_all.py

Each notebook is executed in place, so its outputs (tables and charts) are refreshed
and results/model_results.csv plus models/*.joblib are regenerated.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = [
    "01_data_analysis.ipynb",
    "02_linear_polynomial_tree.ipynb",
    "03_knn.ipynb",
    "04_svr.ipynb",
    "05_neural_network.ipynb",
    "06_random_forest.ipynb",
    "07_xgboost.ipynb",
    "08_model_comparison.ipynb",   # must run last: it reads the results of 02-07
]

for name in NOTEBOOKS:
    start = time.time()
    print(f"Running {name} ...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
         "--ExecutePreprocessor.timeout=3600", name],
        cwd=ROOT / "notebooks", check=True,
    )
    print(f"  done in {time.time() - start:.0f} s", flush=True)
print("All notebooks finished. Final model: models/best_model.joblib")
