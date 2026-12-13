# Calories Burnt Prediction

Machine Learning course project (Helwan National University, Fall 2026/2027).
Task: **regression** - predict the calories burnt in a workout from gender, age, height, weight,
duration, heart rate and body temperature (15,000 rows, `exercise.csv` + `calories.csv`
joined one-to-one on `User_ID`; `calories_data.csv` is the same data already merged).

## Repository layout

| Path | What it is |
|---|---|
| `knn_regression.ipynb`, `ridge_regression.ipynb`, `lasso_regression.ipynb`, `linear_regression.ipynb`, `randomforest_regression.ipynb`, `Cal_XGBOOST.ipynb` | Individual, self-contained model notebooks (EDA, cleaning, tuning, evaluation) |
| `notebooks/01_data_analysis.ipynb` | Shared EDA and preprocessing decisions |
| `notebooks/02-07` | The shared pipeline: Linear / Polynomial / Decision Tree, KNN, SVR, MLP, Random Forest, XGBoost |
| `notebooks/08_model_comparison.ipynb` | Final comparison table and justified choice of the best model |
| `src/` | Shared code (split, preprocessing, metrics, plots) so everyone uses the same settings |
| `results/model_results.csv` | Metrics of every model (written by the notebooks) |
| `models/best_model.joblib` | The selected final model |
| `app.py` | Streamlit app (bonus) |
| `reports/` | Final report and Arabic discussion guide |

## Shared experiment rules (same for every model)

- One 80/20 split: `train_test_split(test_size=0.2, random_state=42)` on the merged data in `exercise.csv` order.
- Hyper-parameters tuned with `GridSearchCV` using one shuffled `KFold(5, random_state=42)` and RMSE.
- The test set is used only once, for the final numbers. The best model is chosen by **CV RMSE** on the training data.
- Metrics: MSE, RMSE, MAE, R².

## Results (shared pipeline, test set)

See `results/model_results.csv` and `notebooks/08_model_comparison.ipynb` for the full table.
Individual notebooks (tuned, test set): XGBoost RMSE 1.20 / R² 0.9996 (lr 0.05, depth 5, 1200 trees),
Random Forest 2.63, KNN 4.69, Linear / Ridge / Lasso 11.49.

Note: this dataset looks synthetic (a degree-3 polynomial almost reaches the rounding limit of the
integer target), so very high R² values are expected and are not a sign of data leakage.

## How to run

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows PowerShell (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook                # open any notebook and Run All
python run_all.py               # or: re-run the shared pipeline notebooks 01-08
streamlit run app.py            # the app
```

All notebooks read the CSV files from the repository root, so no path changes are needed.
