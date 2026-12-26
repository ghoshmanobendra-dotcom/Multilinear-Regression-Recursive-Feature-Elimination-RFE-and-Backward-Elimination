# House Price Prediction: Multiple Linear Regression with RFE and Backward Elimination

## Problem statement
Predict the selling price of a house from its physical features and amenities, and keep only the statistically useful predictors using Recursive Feature Elimination (RFE) and Backward Elimination.

## Dataset
`Housing.csv`: 545 rows, 13 columns, no missing values or duplicates.

- **Target:** `price`
- **Numeric:** `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
- **Categorical:** `mainroad`, `guestroom`, `basement`, `hotwaterheating`, `airconditioning`, `prefarea`, `furnishingstatus`

## Workflow
```mermaid
flowchart TD
    A[Load data] --> B[EDA]
    B --> C[Encode categories]
    C --> D[70/30 split and MinMax scaling]
    D --> E[RFE: 13 to 10 features]
    E --> F[OLS, p-value and VIF check]
    F --> G[Drop bedrooms: 9 features]
    G --> H[Residual analysis]
    H --> I[Test evaluation]
    I --> J[Price calculator]
```

## Results
| Model | Features | Train adj. R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| RFE | 10 | 0.660 | 0.652 | 873,925 | 1,168,907 |
| **RFE + p-value pruning (final)** | **9** | **0.658** | **0.648** | **870,180** | **1,175,276** |
| Backward Elimination only | 11 | 0.671 | 0.671 | 832,470 | 1,135,906 |

The 11-feature Backward Elimination model is more accurate because it keeps `basement` and `unfurnished`. The 9-feature model is simpler and follows the RFE → OLS workflow.

## Final equation
`area`, `bathrooms`, `stories` and `parking` are min-max scaled; the rest are 0 or 1. Coefficients are rounded.

```
price = 2,030,000
      + 2,734,000 * area
      + 2,391,000 * bathrooms
      + 1,266,000 * stories
      +   620,000 * mainroad
      +   450,000 * guestroom
      + 1,064,000 * hotwaterheating
      +   820,000 * airconditioning
      +   772,000 * parking
      +   754,000 * prefarea
```

![Actual vs predicted](images/actual_vs_predicted.png)
![Feature impact](images/feature_impact.png)

## Limitations
Residuals are right-skewed and spread out more for expensive houses. A log transform of `price` or a non-linear model may do better.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook house_price_prediction.ipynb
```

## Tech stack
Python, pandas, NumPy, Matplotlib, Seaborn, statsmodels, scikit-learn, Jupyter
