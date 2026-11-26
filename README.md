# California Housing Price Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Scikit--learn](https://img.shields.io/badge/ML-Scikit--learn-orange)
![Task](https://img.shields.io/badge/Task-Regression-brightgreen)

An end-to-end machine learning regression project that estimates median housing values from California housing-block demographic, housing, income, and geographic features. The notebook covers exploratory analysis, preprocessing, baseline modeling, cross-validation model comparison, hyperparameter search, held-out evaluation, residual inspection, and a reusable prediction function.

## Problem

Predict the `median_house_value` target using information about a housing block, including location, median income, housing age, room and bedroom counts, population, households, and ocean proximity. This is a supervised regression problem with a continuous target.

## Dataset

The dataset contains **20,640 rows and 10 columns** (9 predictors plus the target). The `total_bedrooms` feature contains missing values (207 in the source data); the remaining columns are complete. The target has a right-skewed distribution and is capped at $500,001 in the dataset, a limitation to keep in mind when interpreting predictions near the upper end.

| Feature | Description |
|---|---|
| `longitude`, `latitude` | Housing-block coordinates |
| `housing_median_age` | Median age of houses in the block |
| `total_rooms`, `total_bedrooms` | Block-level room and bedroom counts |
| `population`, `households` | Block-level population and household counts |
| `median_income` | Block-level median income (dataset units) |
| `ocean_proximity` | Categorical ocean-proximity group |
| `median_house_value` | Target: median housing value for the block |

## Workflow

```mermaid
flowchart TD
    A[Housing data] --> B[Exploratory analysis]
    B --> C[Train/test split: 80/20]
    C --> D[Preprocessing pipeline]
    D --> E[Baseline: Linear Regression]
    D --> F[Compare models with 5-fold CV]
    F --> G[Select Histogram Gradient Boosting]
    G --> H[GridSearchCV: 243 parameter combinations]
    H --> I[Final evaluation on held-out test set]
    I --> J[Residual analysis]
    J --> K[Reusable prediction function]
```

### 1. Exploratory data analysis

- Inspected data shape, dtypes, summary statistics, and missingness.
- Visualized distributions using histograms/KDE plots and boxplots.
- Examined numerical-feature correlations with a heatmap.
- Identified a right-skewed target, missing values in `total_bedrooms`, and extreme values in several numeric features. Outliers were retained rather than removed using arbitrary thresholds.

### 2. Train/test split

Used an 80/20 train/test split with `random_state=42` (16,512 training observations and 4,128 test observations). The test set was held out for final evaluation.

### 3. Preprocessing

Preprocessing is integrated with the estimators using `Pipeline` and `ColumnTransformer`:

| Feature group | Processing |
|---|---|
| Numeric | Median imputation followed by `StandardScaler` |
| Categorical (`ocean_proximity`) | Most-frequent imputation followed by `OneHotEncoder(handle_unknown="ignore")` |

This keeps preprocessing steps together with model training and allows them to be refitted within each cross-validation fold, rather than preprocessing the entire dataset before validation.

### 4. Baseline

Linear Regression was used as a baseline to establish a reference error before comparing more flexible models.

| Metric | Train | Test |
|---|---:|---:|
| RMSE | 68,433.94 | 70,059.19 |
| MAE | 49,594.84 | 50,670.49 |

### 5. Model comparison

Compared five regressors using 5-fold shuffled cross-validation on the training split. RMSE was the primary comparison metric, with R² also recorded.

| Model | Mean CV RMSE | Mean CV R² |
|---|---:|---:|
| Linear Regression | 68,604.16 | 0.6477 |
| Ridge | 68,595.62 | 0.6478 |
| Lasso | 68,603.23 | 0.6477 |
| Histogram Gradient Boosting | **48,269.60** | **0.8257** |
| Random Forest | 49,499.03 | 0.8167 |

Histogram Gradient Boosting performed best among these candidates in the notebook's cross-validation comparison and was selected for further tuning. The results suggest that a nonlinear tree-based ensemble captures patterns in these features better than the linear models tested.

### 6. Hyperparameter tuning

`GridSearchCV` was used with 5-fold cross-validation and negative RMSE scoring. The grid contained 243 parameter combinations (1,215 fold fits).

| Parameter | Values explored |
|---|---|
| `learning_rate` | 0.03, 0.05, 0.1 |
| `max_depth` | `None`, 3, 6 |
| `max_leaf_nodes` | 15, 31, 63 |
| `min_samples_leaf` | 20, 50, 100 |
| `l2_regularization` | 0.0, 0.1, 1.0 |

Best parameters returned by the search:

```python
{
    "l2_regularization": 0.0,
    "learning_rate": 0.1,
    "max_depth": None,
    "max_leaf_nodes": 63,
    "min_samples_leaf": 20
}
```
The best cross-validation RMSE reported by the search was **47,327.30**.

> **Reproducibility note:** In the current notebook, the final model is manually instantiated with `l2_regularization=0.1`, whereas GridSearchCV's best setting was `0.0`. Therefore, the final test metrics below belong to that manually configured model, not necessarily to `grid.best_estimator_`. This should be reconciled in a future notebook revision.

## Final model results

The manually configured Histogram Gradient Boosting pipeline was evaluated on the train and held-out test data.

| Metric | Train | Test |
|---|---:|---:|
| RMSE | 35,761.86 | **46,333.18** |
| MAE | 24,437.33 | **30,645.44** |
| R² | 0.9043 | **0.8362** |

The test R² indicates that the model explains about 83.6% of the variance in the held-out target values in this split. Test MAE is approximately 30,645 target-value units. The gap between training and test performance suggests some overfitting, so further validation and model refinement may be worthwhile.

## Residual analysis

Residuals (`actual - predicted`) were inspected using:

- A residuals-versus-predictions scatter plot to look for systematic patterns and changes in error spread.
- A residual histogram with KDE to inspect the shape, skew, and concentration of prediction errors.

These diagnostics provide context beyond the aggregate RMSE, MAE, and R² metrics.

## Prediction example

The notebook defines `predict_house_price()` to package a new observation into a DataFrame with the expected feature names and call the fitted pipeline. The pipeline handles imputation and encoding automatically, including a missing `total_bedrooms` value.

Example input from the notebook:

```python
example_pred = predict_house_price(
    model=hgb_best_param,
    longitude=-122.230,
    latitude=37.880,
    housing_median_age=41,
    total_rooms=880,
    total_bedrooms=129,
    population=322,
    households=126,
    median_income=8.3252,
    ocean_proximity="NEAR BAY"
)
# Example prediction: 432650.09
```

The function returns a numeric prediction for the median housing value. This example demonstrates inference from a single record; it is not a claim of a real-world appraisal.

## Tools & libraries

- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn: `Pipeline`, `ColumnTransformer`, imputers, `StandardScaler`, `OneHotEncoder`, linear models, ensemble regressors, `KFold`, `cross_validate`-style evaluation, `GridSearchCV`, and regression metrics

## Key takeaways

- Built a reproducible preprocessing/model pipeline for mixed numerical and categorical features.
- Established a linear-regression baseline and compared multiple model families with cross-validation.
- Used CV results to choose a nonlinear ensemble for further tuning.
- Evaluated generalization on a separate holdout set and inspected residuals.
- Created a reusable prediction function for single-record inference.

## Limitations & next steps

- **Target ceiling:** The dataset's target is capped at $500,001, which limits interpretation of high-value predictions.
- **Geographic validation:** A random split may place geographically similar observations in both train and test sets. A geographic or spatially informed split would provide a more demanding assessment of generalization to new areas.
- **Feature engineering:** Consider deriving rooms/bedrooms per household, population per household, and other meaningful ratios, then validate whether they improve performance.
- **Model consistency:** Use `grid.best_estimator_` for final fitting/evaluation (or rerun tuning and consistently use the selected parameters) to align reported test metrics with the search result.
- **Further diagnostics:** Explore error behavior across income bands, locations, and target-value ranges; consider alternative metrics or transformations if justified.

## Conclusion

This project demonstrates a full, practical regression workflow: exploratory analysis, preprocessing, baseline creation, cross-validation model comparison, hyperparameter tuning, held-out evaluation, residual diagnostics, and inference. Histogram Gradient Boosting outperformed the tested linear models and Random Forest in the notebook's cross-validation experiment, achieving a held-out test R² of 0.8362 with the manually configured final pipeline. The work also identifies concrete next steps for more rigorous evaluation and refinement.
