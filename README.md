# House Price Prediction — Regression Project

## Overview
An end-to-end regression workflow that compares a mean baseline, Linear Regression, Ridge Regression, Decision Tree, and Random Forest to estimate house prices.

## Dataset
The project first attempts to load the public California Housing dataset through scikit-learn. If it cannot download the dataset, it uses `data/housing_data.csv`, a **synthetic demonstration dataset** bundled so the project can still run offline. Do not present synthetic fallback results as real housing-market findings. For formal evaluation, use a genuine public housing dataset and document its source.

## Features
- Dataset profiling and missing-value checks
- Numeric imputation and scaling
- Categorical imputation and one-hot encoding
- Train/test split
- Baseline and regression model comparison
- Five-fold cross-validation on the training set
- MAE, RMSE and R-squared evaluation
- Actual-vs-predicted, model-comparison and residual charts
- Feature-importance chart when supported by the selected model
- Saved trained model (`joblib`)

## Setup (Windows / VS Code)
1. Open this folder in VS Code.
2. Open Terminal → New Terminal.
3. Create and activate a virtual environment (optional but recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
4. Install dependencies:
   ```bash
   python -m pip install -r requirements.txt
   ```
5. Run:
   ```bash
   python house_price_prediction.py
   ```

## Outputs
Generated in `outputs/`:
- `01_actual_vs_predicted.png`
- `02_model_comparison.png`
- `03_residual_distribution.png`
- `04_feature_importance.png` (when supported)
- `model_comparison.csv`
- `analysis_summary.txt`
- `best_house_price_model.joblib`

## Important limitation
This is an educational regression project, not a certified property valuation tool. Predictions depend on the dataset, features, and geographic coverage. A model trained on one region should not be used to price homes in another region without suitable data and validation.
