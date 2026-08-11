from __future__ import annotations

from pathlib import Path
import json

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

    # Clean invalid values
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

    # Cyclical features
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Distance engineering
    df["distance_squared"] = df["distance"] ** 2
    df["distance_log"] = np.log1p(df["distance"])

    # Geographic features
    df["lat_difference"] = df["delivery_lat"] - df["pickup_lat"]
    df["lon_difference"] = df["delivery_lon"] - df["pickup_lon"]

    df["geo_distance"] = np.sqrt(
        df["lat_difference"] ** 2
        + df["lon_difference"] ** 2
    )

    # Interaction features
    df["distance_x_quote"] = (
        df["distance"] * df["quote_signal"]
    )

    df["distance_x_market"] = (
        df["distance"] * df["market_index"]
    )

    df["weight_x_distance"] = (
        df["weight"] * df["distance"]
    )

    df["weight_per_distance"] = (
        df["weight"] / df["distance"]
    )

    df["quote_x_market"] = (
        df["quote_signal"] * df["market_index"]
    )

    return df.drop(
        columns=["load_id", "date", "posted_rate"],
        errors="ignore",
    )


def main() -> None:

    print("\nSPOTTER — LOG-XGBOOST V2 TUNING EXPERIMENT\n")

    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    print(f"Dataset: {df.shape}")

    # Strict temporal split
    train_df = df[df["date"] < "2025-10-01"].copy()

    val_df = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print(f"Training rows:   {len(train_df):,}")
    print(f"Validation rows: {len(val_df):,}")

    y_train = train_df["posted_rate"]
    y_val = val_df["posted_rate"]

    X_train = build_features(train_df)
    X_val = build_features(val_df)

    categorical = [
        "pickup",
        "delivery",
        "equipment",
    ]

    numeric = [
        c for c in X_train.columns
        if c not in categorical
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical,
            ),
            (
                "numeric",
                "passthrough",
                numeric,
            ),
        ]
    )

    X_train_encoded = preprocessor.fit_transform(X_train)
    X_val_encoded = preprocessor.transform(X_val)

    print(
        f"Features after encoding: "
        f"{X_train_encoded.shape[1]}"
    )

    # Log target
    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    print("\nTraining tuned Log-XGBoost V2...\n")

    model = xgb.XGBRegressor(
        n_estimators=2500,
        learning_rate=0.025,
        max_depth=6,
        min_child_weight=3,
        subsample=0.90,
        colsample_bytree=0.90,
        gamma=0.0,
        reg_alpha=0.02,
        reg_lambda=1.0,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        early_stopping_rounds=150,
    )

    model.fit(
        X_train_encoded,
        y_train_log,
        eval_set=[
            (X_val_encoded, y_val_log)
        ],
        verbose=100,
    )

    # Back-transform predictions
    predictions = np.expm1(
        model.predict(X_val_encoded)
    )

    predictions = np.maximum(
        predictions,
        0
    )

    mae = mean_absolute_error(
        y_val,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val,
            predictions
        )
    )

    r2 = r2_score(
        y_val,
        predictions
    )

    mape = (
        np.mean(
            np.abs(
                (y_val - predictions)
                / y_val
            )
        )
        * 100
    )

    print("\n" + "=" * 50)
    print("LOG-XGBOOST V2 RESULTS")
    print("=" * 50)

    print(f"MAE:  ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"R²:    {r2:.4f}")
    print(f"MAPE:  {mape:.2f}%")
    print(
        f"Best iteration: "
        f"{model.best_iteration}"
    )

    print("\nComparison with current champion:")

    print("Current champion:")
    print("MAE  $128.15")
    print("RMSE $652.55")
    print("R²   0.8178")
    print("MAPE 5.91%")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR
        / "spotter_xgb_log_v2_model.joblib"
    )

    joblib.dump(
        {
            "model": model,
            "preprocessor": preprocessor,
        },
        model_path,
    )

    metrics = {
        "model": "Log-XGBoost V2",
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
        "best_iteration": int(
            model.best_iteration
        ),
    }

    metrics_path = (
        MODEL_DIR
        / "xgb_log_v2_metrics.json"
    )

    with open(
        metrics_path,
        "w"
    ) as f:
        json.dump(
            metrics,
            f,
            indent=2
        )

    print(f"\nModel saved: {model_path}")
    print(
        f"Metrics saved: {metrics_path}"
    )

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()