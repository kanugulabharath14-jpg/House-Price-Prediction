"""
House Price Prediction - end-to-end regression project.

The bundled CSV is a clearly labelled synthetic demonstration dataset so the
project runs offline. The script also optionally downloads the real California
Housing dataset from scikit-learn when internet access is available.
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.dummy import DummyRegressor
import joblib

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)
RANDOM_STATE = 42

def load_data():
    """Try real public California Housing data; use bundled offline demo otherwise."""
    try:
        from sklearn.datasets import fetch_california_housing
        bunch = fetch_california_housing(as_frame=True, download_if_missing=True)
        data = bunch.frame.copy()
        data = data.rename(columns={"MedHouseVal": "price"})
        print("Dataset source: California Housing (scikit-learn public dataset).")
        return data, "California Housing (public)"
    except Exception as exc:
        fallback = DATA_DIR / "housing_data.csv"
        if not fallback.exists():
            raise FileNotFoundError(
                "Could not download California Housing and no fallback CSV exists."
            ) from exc
        print("NOTICE: Could not download California Housing.")
        print("Using bundled SYNTHETIC demonstration data instead.")
        print("For a formal submission, replace it with a real public housing dataset.")
        return pd.read_csv(fallback), "Synthetic demonstration (bundled)"

def build_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])

def main():
    data, source = load_data()
    if "price" not in data.columns:
        raise ValueError("Dataset must contain a target column named 'price'.")
    data = data.dropna(subset=["price"]).copy()
    X = data.drop(columns=["price"])
    y = data["price"].astype(float)

    if len(data) < 50:
        raise ValueError("Dataset is too small. Provide at least 50 rows.")

    print("\nDATA OVERVIEW")
    print("-" * 55)
    print(f"Dataset source: {source}")
    print(f"Rows: {data.shape[0]} | Columns: {data.shape[1]}")
    print(f"Missing feature values: {int(X.isna().sum().sum())}")
    print(f"Duplicate rows: {int(data.duplicated().sum())}")
    print(f"Average target price: {y.mean():,.2f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    models = {
        "Baseline (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=160, max_depth=18, min_samples_leaf=2,
            random_state=RANDOM_STATE, n_jobs=-1
        )
    }

    results = []
    fitted = {}
    for name, model in models.items():
        pipe = Pipeline([("preprocess", build_preprocessor(X_train)), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        r2 = float(r2_score(y_test, pred))
        results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
        fitted[name] = pipe
        print(f"{name:20s} | MAE: {mae:,.2f} | RMSE: {rmse:,.2f} | R2: {r2:.4f}")

    results_df = pd.DataFrame(results).sort_values("RMSE")
    results_df.to_csv(OUT_DIR / "model_comparison.csv", index=False)
    best_name = results_df.iloc[0]["Model"]
    best_model = fitted[best_name]
    best_predictions = best_model.predict(X_test)
    joblib.dump(best_model, OUT_DIR / "best_house_price_model.joblib")

    # Cross-validation on the training set for the strongest non-baseline model.
    cv_name = results_df[results_df["Model"] != "Baseline (mean)"].iloc[0]["Model"]
    cv_model = fitted[cv_name]
    cv_scores = cross_val_score(
        cv_model, X_train, y_train, cv=5,
        scoring="neg_root_mean_squared_error", n_jobs=None
    )
    cv_rmse = -cv_scores
    with open(OUT_DIR / "analysis_summary.txt", "w", encoding="utf-8") as f:
        f.write("HOUSE PRICE PREDICTION - ANALYSIS SUMMARY\n")
        f.write("=" * 48 + "\n")
        f.write(f"Dataset source: {source}\n")
        f.write(f"Records: {len(data)}\n")
        f.write(f"Features: {X.shape[1]}\n")
        f.write(f"Best model by test RMSE: {best_name}\n")
        f.write(f"Best model MAE: {results_df.iloc[0]['MAE']:.4f}\n")
        f.write(f"Best model RMSE: {results_df.iloc[0]['RMSE']:.4f}\n")
        f.write(f"Best model R2: {results_df.iloc[0]['R2']:.4f}\n")
        f.write(f"5-fold CV RMSE for {cv_name}: {cv_rmse.mean():.4f} +/- {cv_rmse.std():.4f}\n")
        f.write("\nMetrics are estimates on held-out data; performance depends on dataset quality.\n")
        f.write("Synthetic fallback data is for demonstration only, not real market valuation.\n")

    # Chart 1: actual vs predicted
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, best_predictions, alpha=0.55)
    low = min(float(y_test.min()), float(best_predictions.min()))
    high = max(float(y_test.max()), float(best_predictions.max()))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual price")
    plt.ylabel("Predicted price")
    plt.title(f"Actual vs Predicted - {best_name}")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_actual_vs_predicted.png", dpi=160)
    plt.close()

    # Chart 2: model comparison
    plot_df = results_df.sort_values("RMSE")
    plt.figure(figsize=(9, 5))
    plt.bar(plot_df["Model"], plot_df["RMSE"])
    plt.ylabel("RMSE (lower is better)")
    plt.title("Model Comparison by RMSE")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "02_model_comparison.png", dpi=160)
    plt.close()

    # Chart 3: residual distribution
    residuals = y_test.to_numpy() - best_predictions
    plt.figure(figsize=(8, 5))
    plt.hist(residuals, bins=30, edgecolor="black")
    plt.xlabel("Actual - Predicted")
    plt.ylabel("Frequency")
    plt.title("Prediction Error Distribution")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "03_residual_distribution.png", dpi=160)
    plt.close()

    # Feature importance: tree importance or absolute linear-model coefficients.
    final_estimator = best_model.named_steps["model"]
    try:
        names = best_model.named_steps["preprocess"].get_feature_names_out()
        if hasattr(final_estimator, "feature_importances_"):
            values = final_estimator.feature_importances_
            importance_label = "Feature importance"
        elif hasattr(final_estimator, "coef_"):
            values = np.abs(np.ravel(final_estimator.coef_))
            importance_label = "Absolute coefficient magnitude"
        else:
            values = None
        if values is not None and len(values) == len(names):
            top = pd.Series(values, index=names).sort_values(ascending=False).head(12)
            plt.figure(figsize=(9, 6))
            top.sort_values().plot(kind="barh")
            plt.xlabel(importance_label)
            plt.title(f"Top Feature Contributions - {best_name}")
            plt.tight_layout()
            plt.savefig(OUT_DIR / "04_feature_importance.png", dpi=160)
            plt.close()
    except Exception as exc:
        warnings.warn(f"Could not create feature importance chart: {exc}")

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"5-fold CV RMSE ({cv_name}): {cv_rmse.mean():,.2f} +/- {cv_rmse.std():,.2f}")
    print(f"\nSUCCESS! Charts, model and summary saved in: {OUT_DIR}")

def predict_custom_house():
    """Load saved model and predict one house using dataset feature names."""
    model_path = OUT_DIR / "best_house_price_model.joblib"
    if not model_path.exists():
        print("Run the main analysis first to train and save a model.")
        return
    model = joblib.load(model_path)
    sample = pd.read_csv(DATA_DIR / "housing_data.csv").drop(columns=["price"]).head(1)
    print("\nDemo prediction using the first sample row:")
    print(sample.to_string(index=False))
    print(f"Predicted price: {model.predict(sample)[0]:,.2f}")

if __name__ == "__main__":
    main()
