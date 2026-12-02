# Comparative Implementation of Machine Learning Regression Algorithms

**Programming part: House Price Prediction**

**Name:** Muhammad Majid Ali | **Registration No.:** FA23-BAI-045
**Code:** `Regression_Comparison_FA23-BAI-045.ipynb`

## 1. Setup

| Item | Value |
|---|---|
| Dataset | California Housing (1990 census), 20,640 districts |
| Target | `median_house_value` (US dollars) |
| Input features | 8 numeric, 1 categorical (`ocean_proximity`), 3 engineered ratios |
| Split | 80:20, 16,512 training rows and 4,128 test rows, seed 45 |
| Tuning | Small grid per model (none for Linear Regression), 3-fold cross-validation on the training set only |

**Preprocessing**

- 207 missing `total_bedrooms` values: the affected columns are filled with the training median.
- `ocean_proximity` is one-hot encoded.
- New features: rooms per household, bedrooms per room, population per household.
- Standard scaling for Linear Regression, Neural Network and KNN. Tree-based models do not need it.
- All steps are fitted on the training data only, so nothing leaks from the test set.

## 2. Comparative performance table (test set)

| Rank | Algorithm | MAE | MSE | RMSE | R² |
|---:|---|---:|---:|---:|---:|
| 1 | XGBoost | $28,451 | 1,883,003,074 | $43,394 | 0.8581 |
| 2 | Random Forest | $31,696 | 2,244,229,561 | $47,373 | 0.8309 |
| 3 | Neural Network | $34,820 | 2,675,485,047 | $51,725 | 0.7984 |
| 4 | Decision Tree | $38,745 | 3,294,325,019 | $57,396 | 0.7517 |
| 5 | KNN | $40,261 | 3,573,167,232 | $59,776 | 0.7307 |
| 6 | Linear Regression | $49,553 | 4,861,567,225 | $69,725 | 0.6336 |

Lower is better for MAE, MSE and RMSE. Higher is better for R².

## 3. Overfitting check

| Algorithm | Train R² | Test R² | Cross-validation RMSE | Time (s) |
|---|---:|---:|---:|---:|
| XGBoost | 0.9733 | 0.8581 | $45,187 | 11.0 |
| Random Forest | 0.9759 | 0.8309 | $49,789 | 32.6 |
| Neural Network | 0.8366 | 0.7984 | $55,925 | 22.6 |
| Decision Tree | 0.8447 | 0.7517 | $59,322 | 1.5 |
| KNN | 1.0000 | 0.7307 | $60,512 | 4.2 |
| Linear Regression | 0.6580 | 0.6336 | $73,719 | 1.3 |

Time covers tuning and the final fit, measured on a CPU.

## 4. Best settings found

| Algorithm | Settings |
|---|---|
| Linear Regression | None to tune |
| Decision Tree | max_depth = 12, min_samples_leaf = 10 |
| Random Forest | 200 trees, max_features = 0.33 |
| Neural Network | Hidden layers (64, 32), alpha = 0.01, early stopping |
| XGBoost | 600 trees, max_depth = 7, learning_rate = 0.05 |
| KNN | k = 9, distance weights |

## 5. Actual vs. predicted values

The scatter plots for all six models are in Section 7 of the notebook. XGBoost points lie closest to the perfect-prediction line. Linear Regression has the widest spread and predicts a few negative prices.

## 6. Strengths and limitations

| Algorithm | Strengths | Limitations | Seen in this experiment |
|---|---|---|---|
| **Linear Regression** | Very fast; coefficients are easy to interpret | Captures only straight-line effects; sensitive to outliers | Weakest (R² 0.634). Train R² is also low (0.658), so it underfits |
| **Decision Tree** | Easy to explain; handles non-linearity; needs no scaling | High variance; predictions are step-like | R² 0.752, with a visible train/test gap (0.845 vs. 0.752) |
| **Random Forest** | Averaging trees cuts variance; strong with little tuning | Slower and larger; harder to interpret; cannot predict outside the training range | Second best (R² 0.831) |
| **Neural Network** | Learns smooth non-linear patterns | Needs scaling and tuning; hard to interpret; tree ensembles often win on tabular data | Third (R² 0.798), with a small train/test gap |
| **XGBoost** | Corrects earlier errors step by step; built-in regularisation | More settings to tune; can overfit; hard to interpret | Best on every test metric (R² 0.858) |
| **KNN** | Simple; no assumption about the shape of the relationship | Slow at prediction time; needs scaling; weakens with many features | R² 0.731. Its train R² of 1.0 is not real skill: with distance weights each training point is its own nearest neighbour |

### Conclusion
**XGBoost is the best algorithm for this problem.** It has the lowest MAE ($28,451) and RMSE ($43,394) and the highest R² (0.858). Its RMSE is 8.4% lower than Random Forest and 37.8% lower than Linear Regression. It also ranks first in cross-validation on the training data, so the result does not depend only on this one test split.

**Why it wins:** house prices depend on location and income in non-linear, interacting ways. Boosted trees model such interactions directly, and each new tree focuses on the errors that remain.

### Limitations
- House values are capped at about $500,000 in this dataset (992 districts), so all models are unreliable for the most expensive areas. This is the vertical line at the right edge of the scatter plots in the notebook.
- XGBoost and Random Forest fit the training data much better than the test data (R² about 0.97 vs. 0.83 to 0.86), so some overfitting remains.
- The tuning grids are small. More tuning could change the gaps between models, especially for the Neural Network.
- The data is from 1990, so these prices do not describe today's market.
