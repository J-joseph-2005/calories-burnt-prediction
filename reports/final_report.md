# Calories Burnt Prediction

**Machine Learning Course Project, Fall Semester 2026/2027**
Helwan National University, Faculty of Computers and Information Technology

| | |
|---|---|
| Team | Six members (names to be filled in by the team) |
| Course | Machine Learning |
| Task | Regression: predict the calories burnt during exercise |
| Code | One shared GitHub repository, one branch per member |

---

## 1. Abstract

This project predicts the number of calories burnt during a workout from seven inputs: gender, age, height, weight, exercise duration, heart rate and body temperature.
The two raw files (15,000 users each) were merged on `User_ID`, checked for quality, and split once into 80 % training and 20 % test data that every model shares.
Eight regression models were tuned with 5-fold cross-validation on the training data and evaluated on the same untouched test set with MSE, RMSE, MAE and R²:
Linear Regression and Decision Tree (course models), Polynomial Regression, KNN, SVR and a Neural Network (additional models accepted for this project), and Random Forest and XGBoost (bonus candidates).
The final model, selected by the lowest cross-validated RMSE, is **Polynomial Regression** (degree 3) with a test RMSE of 0.29 calories and R² of 0.99998,
which is at the error floor created by rounding the target to whole numbers. A Streamlit application that loads the saved model completes the project.

## 2. Introduction

Fitness trackers estimate energy expenditure from body measurements and sensor readings. Predicting calories burnt is a typical supervised regression problem: the target is a continuous number and the inputs are a mix of
body characteristics (age, height, weight, gender) and workout measurements (duration, heart rate, body temperature). This project builds, tunes and compares several regression algorithms on this problem
and explains why the best one wins.

## 3. Problem statement

Given the gender, age, height, weight, duration, heart rate and body temperature of a person, predict the calories burnt (`Calories`, a continuous value between 1 and 314 in the data).
The goal is a model that generalizes to unseen users, so every model is judged on data it never saw during training or tuning.

## 4. Objectives

1. Build a reproducible pipeline: merge, check and prepare the data without leakage.
2. Train every suitable regression model, tune it with `GridSearchCV`, and compare all models fairly.
3. Evaluate with MSE, RMSE, MAE and R², explain the metrics, and choose the final model with a clear rule.
4. Deliver the work as a team on GitHub, with identifiable contributions from each member.
5. Bonus: newer tree-based model versions (Random Forest, XGBoost) and a simple prediction app (Streamlit).

## 5. Dataset description

| File | Rows | Columns |
|---|---|---|
| `exercise.csv` | 15,000 | User_ID, Gender, Age, Height, Weight, Duration, Heart_Rate, Body_Temp |
| `calories.csv` | 15,000 | User_ID, Calories (target) |

| Feature | Meaning | Range in the data |
|---|---|---|
| Gender | male / female | 7,553 female, 7,447 male |
| Age | years | 20 to 79 |
| Height | cm | 123 to 222 |
| Weight | kg | 36 to 132 |
| Duration | minutes of exercise | 1 to 30 |
| Heart_Rate | beats per minute | 67 to 128 |
| Body_Temp | degrees Celsius | 37.1 to 41.5 |
| **Calories** | target | 1 to 314 (mean about 90) |

Both files hold exactly the same 15,000 unique `User_ID`s, so the merge is a one-to-one join with no row lost. The provided materials do not state where the files originally come from.

## 6. Exploratory data analysis

Full code and charts: `notebooks/01_data_analysis.ipynb`.

![Target distribution](figures/eda_target_distribution.png)

Calories are moderately right-skewed (skewness 0.51), so no target transformation is needed.

![Correlation heatmap](figures/eda_correlation_heatmap.png)

`Duration` (r = 0.96), `Heart_Rate` (0.90) and `Body_Temp` (0.82) are strongly related to calories; `Age` (0.15), `Weight` (0.04) and `Height` (0.02) are weak *on their own*.
The three strong features are also correlated with each other (longer sessions give higher heart rate and temperature).

![Calories against the three strongest features](figures/eda_scatter_top_features.png)

The scatter plots are curved, which anticipates that a straight line will underfit. Body temperature rises with session length (about 37.7 °C at 1 minute and 40.9 °C at 30 minutes).

![Outlier box plots](figures/eda_outliers_boxplots.png)

## 7. Data preprocessing

| Issue | Finding | Decision |
|---|---|---|
| Merge | 15,000 unique `User_ID`s in both files | Inner join with `validate="one_to_one"`; 15,000 rows kept |
| Missing values | None | Nothing to impute (rows with missing values would be dropped as a safety net) |
| Duplicates | No duplicate IDs or rows; one pair of users identical except `User_ID` | Kept: two different users with the same rounded measurements |
| Outliers | Body_Temp 369 (all on the low side), Height 14, Weight 6, Heart_Rate 1, Calories 4 (IQR rule) | Kept: valid values (the 369 low temperatures belong to very short sessions, mean 1.4 minutes). Capping them did not improve cross-validated RMSE (Linear 11.270 to 11.294, KNN 5.045 to 5.080) |
| Class imbalance | Not applicable | The target is continuous |
| Encoding | `Gender` is text | `Gender_male` (male = 1, female = 0) |
| Scaling | Features on different ranges | `StandardScaler` inside the Pipeline for KNN, SVR and MLP (and Polynomial/Linear); target scaling for SVR and MLP; not needed for tree models |
| Identifier | `User_ID` carries no signal | Removed from the features |
| Leakage | Target never in X; learned steps inside Pipelines | Verified in the notebooks |

**Shared split.** One 80/20 split with `random_state = 42` (12,000 training and 3,000 test users) is created by `src/preprocessing.py` and used by every model.
The test set is used only for the final evaluation. All tuning uses 5-fold shuffled cross-validation on the training set with the same fold generator for every model.

Note on the assignment's "large and messy dataset" criterion: this dataset has 15,000 rows but is already very clean (no missing values, no duplicates). We documented each quality check and the outlier decision instead of inventing problems.

## 8. Methodology

1. **Pipelines.** Any step that learns from data (scaler, polynomial expansion, target scaler) lives inside a scikit-learn `Pipeline`, so during cross-validation it is fitted on the training folds only.
2. **Hyperparameter tuning.** `GridSearchCV` with 5 folds and the scoring `neg_root_mean_squared_error`. Grids are intentionally small so the project runs on an ordinary laptop without a GPU.
3. **Final evaluation.** The best pipeline is refitted on the whole training set and evaluated once on the test set.
4. **Model selection.** The final model is the one with the lowest *cross-validated* RMSE. The test set confirms but does not choose.
5. **Baseline.** A `DummyRegressor` that predicts the training mean gives RMSE 63.57 and R² -0.001; it is not counted as a model.

## 9. Models

Model status: *Course* = covered in the uploaded lectures; *Additional* = not in the uploaded lectures, accepted for this project; *Bonus B1* = upgrade of the course Decision Tree.

| Model | Status | Short description |
|---|---|---|
| Linear Regression | Course | Straight-line (hyperplane) fit by least squares; the only model without hyperparameters |
| Decision Tree | Course | Splits users with yes/no questions; each leaf predicts the mean calories of its users |
| Polynomial Regression | Additional | Linear regression on polynomial features (powers and interactions), so it can fit curves |
| KNN | Additional | Predicts the distance-weighted average calories of the k most similar training users |
| SVR | Additional | Fits a function inside an epsilon tube using an RBF kernel; only support vectors shape the model |
| Neural Network (MLP) | Additional | Layers of neurons with ReLU activation trained with Adam and early stopping |
| Random Forest | Bonus B1 | Average of many decision trees trained on bootstrap samples |
| XGBoost | Bonus B1 | Trees built one after another, each correcting the errors of the previous ones |

Simple and multiple linear regression are two forms of the same algorithm, so only the multiple version is counted. The Polynomial model is Linear Regression on expanded features, listed separately only because it is evaluated as its own configuration.

## 10. Hyperparameter tuning

| Model | Search space | Fits | Best parameters |
|---|---|---|---|
| Linear Regression | none | CV only | none |
| Polynomial | degree in {1, 2, 3, 4} | 20 | degree = 3 |
| Decision Tree | max_depth in {4, 6, 8, 10, 12, 16, None}, min_samples_leaf in {1, 3, 5, 10} | 140 | max_depth = 16, min_samples_leaf = 3 |
| KNN | n_neighbors in {3, 5, 7, 9, 11, 13, 15, 19, 25, 35}, weights in {uniform, distance}, p in {1, 2} | 200 | n_neighbors = 9, weights = distance, p = 2 |
| SVR (RBF) | C in {10, 100, 1000}, gamma in {0.05, scale, 0.3}, epsilon in {0.01, 0.1} | 90 | C = 1000, gamma = 0.05, epsilon = 0.01 |
| MLP | hidden layers in {(32), (64, 32), (128, 64)}, alpha in {1e-4, 1e-2}, learning rate in {1e-3, 1e-2} | 60 | (128, 64), alpha = 1e-4, learning rate = 0.01 |
| Random Forest (150 trees) | max_depth in {10, 20, None}, min_samples_leaf in {1, 3, 5}, max_features in {0.5, 1.0} | 90 | max_depth = 20, min_samples_leaf = 1, max_features = 1.0 |
| XGBoost | n_estimators in {200, 400}, learning_rate in {0.05, 0.1}, max_depth in {3, 5, 7} | 60 | 400 trees, learning rate 0.1, depth 5 |

For SVR, MLP and XGBoost the best value lies at the edge of the small grid, so a larger search could improve them slightly; this was a deliberate computational compromise.

![KNN cross-validation curves](figures/knn_cv_curves.png)

## 11. Evaluation metrics

| Metric | Formula idea | How to read it |
|---|---|---|
| MSE | average of (actual - predicted)² | squared calories; punishes large errors heavily |
| RMSE | square root of MSE | typical error in calories; the main metric (also used for tuning and selection) |
| MAE | average of abs(actual - predicted) | average miss in calories; less sensitive to rare large errors |
| R² | 1 - (model error / error of always predicting the mean) | share of the variance explained; 1 is perfect, 0 equals the mean baseline |

R² is not used alone: with several models above 0.99, R² hides large differences in error (KNN has R² 0.9945 but an RMSE about 16 times that of the best model).

## 12. Results and comparison

All numbers below were produced by the notebooks and read from `results/model_results.csv`; they were re-checked by reloading every saved model (`notebooks/08_model_comparison.ipynb`).

| Rank (test RMSE) | Model | Group | Best parameters | CV RMSE | MSE | RMSE | MAE | R² |
|---|---|---|---|---|---|---|---|---|
| 1 | Polynomial Regression | Additional | degree=3 | 0.292 | 0.086 | 0.293 | 0.254 | 0.99998 |
| 2 | SVR | Additional | C=1000, epsilon=0.01, gamma=0.05 | 0.347 | 0.108 | 0.329 | 0.274 | 0.99997 |
| 3 | Neural Network (MLP) | Additional | alpha=0.0001, hidden_layer_sizes=[128, 64], learning_rate_init=0.01 | 0.717 | 0.341 | 0.584 | 0.455 | 0.99992 |
| 4 | XGBoost | Bonus B1 | learning_rate=0.1, max_depth=5, n_estimators=400 | 1.577 | 1.905 | 1.380 | 0.980 | 0.99953 |
| 5 | Random Forest | Bonus B1 | max_depth=20, max_features=1.0, min_samples_leaf=1 | 3.010 | 7.129 | 2.670 | 1.703 | 0.99823 |
| 6 | KNN | Additional | n_neighbors=9, p=2, weights=distance | 5.045 | 22.041 | 4.695 | 3.450 | 0.99454 |
| 7 | Decision Tree | Course | max_depth=16, min_samples_leaf=3 | 5.453 | 26.952 | 5.192 | 3.429 | 0.99332 |
| 8 | Linear Regression | Course | none (no hyperparameters) | 11.270 | 131.996 | 11.489 | 8.442 | 0.96729 |

![Test RMSE and R² of all models](figures/comparison_rmse_r2.png)

![Train versus test RMSE](figures/comparison_train_vs_test.png)

Observations:

- The two **course models are the weakest**: Linear Regression underfits (the relation is curved; its residuals form a U shape and some predictions are negative), and the Decision Tree approximates the curve with steps and overfits moderately (train RMSE 2.32 vs test 5.19).
- **Polynomial Regression, SVR and the MLP** give the lowest errors because the relation is smooth.
- **Random Forest** improves the Decision Tree about 1.9 times and **XGBoost** about 3.8 times (RMSE 2.67 and 1.38 versus 5.19), which supports their use as newer tree-based versions (bonus B1).
- **KNN** (test RMSE 4.69, MAE 3.45, R² 0.9945) ranks number 6 of 8: better than the Decision Tree and Linear Regression, worse than the smooth models and the ensembles.
  Its training RMSE of 0 is an artifact of distance weighting, not real overfitting.

### KNN in detail

Notebook: `notebooks/03_knn.ipynb`. Scaling lowers the CV RMSE of KNN (k = 5) from 7.55 to 5.45. GridSearchCV chose `n_neighbors = 9`, `weights = "distance"`, `p = 2` (CV RMSE 5.045);
test RMSE is 4.69 and the residuals are centered on 0 with a spread that grows at high calories. A cross-validated feature experiment showed that dropping `Height` alone lowers the CV RMSE from 5.05 to 4.49,
while removing `Gender` and `Weight` as well makes it much worse (7.97). The main KNN keeps all features for a fair comparison.

![KNN actual versus predicted](figures/knn_actual_vs_predicted.png)

![KNN residual analysis](figures/knn_residuals.png)

## 13. Best model selection and justification

The selected model is **Polynomial Regression** with degree 3 (CV RMSE 0.292, test RMSE 0.293, MAE 0.254, R² 0.99998).

- It has the **lowest cross-validated RMSE**, and the test set confirms it (train 0.289 vs test 0.293: no overfitting).
- Every `Calories` value is a whole number, so rounding alone produces an error of about 1/sqrt(12) = 0.289 calories. The polynomial model reaches this floor, so no model can be meaningfully better on this data.
- SVR is a very close second (CV 0.347, test 0.329); the polynomial model is simpler to explain, faster, and its saved file is about 6 KB.
- Complexity and overfitting were considered together with RMSE and MAE, not R² alone.

## 14. Application (bonus B2)

`app.py` (repository root) trains the tuned XGBoost model of `Cal_XGBOOST.ipynb` (learning rate 0.05, depth 5, 1200 trees; test RMSE about 1.20 kcal) on first run, saves it to `model.joblib` and reloads it afterwards. It never hardcodes predictions, bounds the seven inputs to the range of the real data, and shows the predicted calories with the model's test error. It was tested with Streamlit's `AppTest`.
Run it with `streamlit run app.py`.

## 15. Limitations and possible improvements

- The data looks **synthetic/smooth** (R² of 1.0000 and an error equal to the rounding floor). On real wearable data, with noise and missing values, a degree-3 polynomial would probably not dominate, and the ranking could change.
- The dataset is clean, so the cleaning steps had little to do; the "large and messy" criterion is only partly met.
- Small grids: SVR, MLP and XGBoost have best values at the grid edge; bigger searches or repeated cross-validation could help. Results use one split and one random seed.
- KNN could improve with feature selection (drop `Height`) or feature weighting.
- Only 3,000 test users and a single split: confidence intervals were not computed.
- The app does not explain its predictions and warns only about out-of-range inputs.

## 16. Conclusion

All eight models were trained and evaluated under identical conditions. Smooth models (Polynomial, SVR, MLP) clearly beat the tree-based and distance-based models on this smooth dataset, and the tree upgrades (Random Forest, XGBoost) clearly beat the single Decision Tree.
Polynomial Regression of degree 3 was selected by cross-validation and reaches the accuracy limit set by rounding, with a test RMSE of 0.29 calories. KNN, with RMSE 4.69 and R² 0.9945, is a simple and reasonably accurate model that is outperformed by smoother models here.

## 17. References

1. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
2. Chen, T. and Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. *Proceedings of the 22nd ACM SIGKDD Conference*, 785-794.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5-32.
4. Harris, C. R. et al. (2020). Array programming with NumPy. *Nature*, 585, 357-362.
5. McKinney, W. (2010). Data Structures for Statistical Computing in Python. *Proceedings of the 9th Python in Science Conference*.
6. Hunter, J. D. (2007). Matplotlib: A 2D Graphics Environment. *Computing in Science & Engineering*, 9(3), 90-95.
7. Streamlit documentation, https://docs.streamlit.io
8. Course materials: Machine Learning, Helwan National University (Week 5 Linear Regression, Section 8 Decision Trees) and the project requirements document.

## 18. Team contributions

Each member owns the code, the results and the explanation of the part below. The commit history of the member's branch is the evidence of the work; **replace the member labels with real names and adjust the table to what each person actually did.**

| Member | Name | Responsibility | Files |
|---|---|---|---|
| 1 | | Data inspection, merge, EDA, shared preprocessing, Linear, Polynomial and Decision Tree | `notebooks/01_data_analysis.ipynb`, `notebooks/02_linear_polynomial_tree.ipynb`, `linear_regression.ipynb`, `src/preprocessing.py` |
| 2 | | KNN Regressor (Pipeline, StandardScaler, GridSearchCV, evaluation, plots) | `notebooks/03_knn.ipynb`, `knn_regression.ipynb` (also `ridge_regression.ipynb`) |
| 3 | | Support Vector Regression | `notebooks/04_svr.ipynb`, `lasso_regression.ipynb` (Lasso is an extra model) |
| 4 | | Neural Network (MLPRegressor) | `notebooks/05_neural_network.ipynb` |
| 5 | | Random Forest and feature importance | `notebooks/06_random_forest.ipynb`, `randomforest_regression.ipynb` |
| 6 | | XGBoost, Streamlit app, integration | `notebooks/07_xgboost.ipynb`, `notebooks/08_model_comparison.ipynb`, `src/comparison.py`, `Cal_XGBOOST.ipynb`, `app.py` |
| All | | Shared evaluation code, report, discussion | `src/evaluation.py`, `src/utils.py`, `src/plots.py`, `reports/` |
