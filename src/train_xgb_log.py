from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train-test (1).csv"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Clean impossible weights
    df.loc[df["weight"] <= 0, "weight"] = np.nan
    df["weight"] = df["weight"].fillna(df["weight"].median())
    df["market_index"] = df["market_index"].fillna(
        df["market_index"].median()
    )

    # Date features
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Cyclical date features
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Distance transformations
    df["distance_squared"] = df["distance"] ** 2
    df["distance_log"] = np.log1p(df["distance"])

    # Geographic distance approximation
    lat_diff = df["delivery_lat"] - df["pickup_lat"]
    lon_diff = df["delivery_lon"] - df["pickup_lon"]

    df["lat_difference"] = lat_diff
    df["lon_difference"] = lon_diff
    df["geo_distance"] = np.sqrt(lat_diff**2 + lon_diff**2)

    # Interactions
    df["distance_x_quote"] = df["distance"] * df["quote_signal"]
    df["distance_x_market"] = df["distance"] * df["market_index"]
    df["weight_x_distance"] = df["weight"] * df["distance"]

    # Remove identifiers / target / raw date
    drop_cols = ["load_id", "date", "posted_rate"]

    return df.drop(columns=drop_cols, errors="ignore")


def main() -> None:
    print("\nSPOTTER — LOG-TARGET XGBOOST EXPERIMENT\n")

    print("Loading data...")
    df = pd.read_csv(DATA_PATH)

    print(f"Dataset: {df.shape}")

    df["date"] = pd.to_datetime(df["date"])

    # Temporal split
    train_df = df[df["date"] < "2025-10-01"].copy()
    val_df = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print(f"Training rows:   {len(train_df):,}")
    print(f"Validation rows: {len(val_df):,}")

    y_train = train_df["posted_rate"].copy()
    y_val = val_df["posted_rate"].copy()

    X_train = build_features(train_df)
    X_val = build_features(val_df)

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
    ]

    numeric_features = [
        col
        for col in X_train.columns
        if col not in categorical_features
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_features,
            ),
            (
                "numeric",
                "passthrough",
                numeric_features,
            ),
        ]
    )

    print(f"Features before encoding: {X_train.shape[1]}")

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_val_encoded = preprocessor.transform(X_val)

    print(
        f"Features after encoding: {X_train_encoded.shape[1]}"
    )

    # ---------------------------------------------------------
    # LOG TARGET
    # ---------------------------------------------------------

    y_train_log = np.log1p(y_train)

    print("\nTraining XGBoost on log1p(posted_rate)...")

    model = xgb.XGBRegressor(
        n_estimators=1500,
        learning_rate=0.035,
        max_depth=7,
        min_child_weight=4,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.05,
        reg_lambda=1.5,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        early_stopping_rounds=100,
    )

    model.fit(
        X_train_encoded,
        y_train_log,
        eval_set=[
            (X_val_encoded, np.log1p(y_val))
        ],
        verbose=100,
    )

    # Convert predictions back to dollar scale
    predictions_log = model.predict(X_val_encoded)
    predictions = np.expm1(predictions_log)

    # Never allow negative predictions
    predictions = np.maximum(predictions, 0)

    mae = mean_absolute_error(y_val, predictions)
    rmse = np.sqrt(
        mean_squared_error(y_val, predictions)
    )
    r2 = r2_score(y_val, predictions)

    nonzero = y_val != 0
    mape = np.mean(
        np.abs(
            (y_val[nonzero] - predictions[nonzero])
            / y_val[nonzero]
        )
    ) * 100

    print("\nLOG-TARGET RESULTS")
    print(f"MAE:  ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R²:    {r2:.4f}")
    print(f"MAPE:  {mape:.2f}%")
    print(
        f"Best iteration: {model.best_iteration}"
    )

    # Save experiment
    MODEL_DIR.mkdir(exist_ok=True)

    output_model = (
        MODEL_DIR / "spotter_xgb_log_model.joblib"
    )

    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
        },
        output_model,
    )

    metrics = {
        "model": "XGBoost log-target",
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
        "best_iteration": int(model.best_iteration),
    }

    metrics_path = (
        MODEL_DIR / "xgb_log_metrics.json"
    )

    import json

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nModel saved: {output_model}")
    print(f"Metrics saved: {metrics_path}")
    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()