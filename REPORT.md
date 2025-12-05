# Benchmarking Report: GAM vs Tree vs Linear Models

## 1. Dataset Selection
**Dataset**: California Housing Dataset
- **Samples**: ~20,640
- **Features**: 8 (MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude)
- **Target**: Median House Value
- **Justification**: This dataset is a standard benchmark for regression. It contains non-linear relationships (especially spatial features like Latitude/Longitude) and interactions, making it suitable for comparing Linear models (which struggle), GAMs (which handle non-linearities), and Tree models (which handle interactions).

## 2. Methodology
- **Library**: `skpro` for probabilistic regression wrapping and evaluation.
- **Models**:
    - **Linear**: LinearRegression, Ridge, Lasso (wrapped in `ResidualDouble`)
    - **Tree-based**: RandomForest, GradientBoosting, XGBoost (wrapped in `ResidualDouble`)
    - **GAM**: pyGAM `LinearGAM` with splines for all features (wrapped in custom `ResidualDouble`-compatible wrapper)
- **Evaluation**: 5-fold Cross-Validation.
- **Metrics**: MAE, RMSE, CRPS (Probabilistic), Coverage (95% CI).

## 3. Results Summary

| Model | MAE | RMSE | CRPS | Coverage (95%) | Runtime (s) |
|-------|-----|------|------|----------------|-------------|
| **XGBoost** | **0.315** | **0.476** | **0.246** | 0.795 | 0.50 |
| **RandomForest** | 0.330 | 0.506 | 0.281 | 0.563 | 1.03 |
| **GradientBoosting** | 0.404 | 0.571 | 0.301 | 0.872 | 2.04 |
| **GAM** | 0.441 | 0.629 | 0.329 | 0.880 | 1.26 |
| **LinearRegression** | 0.532 | 0.728 | 0.389 | 0.893 | 0.02 |
| **Ridge** | 0.532 | 0.728 | 0.389 | 0.893 | 0.01 |
| **Lasso** | 0.912 | 1.154 | 0.651 | 0.905 | 0.01 |

## 4. Insights & Analysis

### Best Model
**XGBoost** was the best performing model with the lowest RMSE (0.476) and MAE (0.315). It effectively captured the complex structure of the data.

### Model Comparison
- **Linear Models**: Performed poorly (RMSE ~0.73) as expected, due to the inability to model non-linear relationships inherent in housing data (e.g., location effects).
- **GAMs**: Significantly outperformed Linear models (RMSE 0.63 vs 0.73) by modeling non-linear feature effects using splines. However, they lagged behind Tree models. This is likely because standard GAMs are additive ($f(x) = \sum s_i(x_i)$) and do not automatically capture strong interactions between features (e.g., interaction between Latitude and Longitude) unless explicitly specified.
- **Tree-based Models**: Outperformed both Linear and GAM approaches. They naturally handle non-linearities and, crucially, **interactions** between features, which are significant in this dataset.

### Probabilistic Performance
- **Coverage**: 
    - Linear and GAM models had good coverage (~88-89%), close to the nominal 95%, suggesting their variance estimation (via `ResidualDouble`) was reasonable for the residuals.
    - RandomForest had poor coverage (~56%), likely due to underestimating variance or overfitting.
    - XGBoost had decent coverage (~80%) but slightly under-dispersed.

## 5. Conclusion
For the California Housing dataset, Tree-based models (specifically XGBoost) are superior due to their ability to capture complex interactions. GAMs offer a good middle ground with interpretability and better performance than linear models, but fall short when interactions are key.
