from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train-test (1).csv"
MODEL_DIR = ROOT / "models"

RANDOM_STATE = 42


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # ---------------------------------------------------------
    # Clean invalid values
    # ---------------------------------------------------------

    # Negative weights are impossible.
    df.loc[df["weight"] <= 0, "weight"] = np.nan

    # Median imputation
    df["weight"] = df["weight"].fillna(df["weight"].median())
    df["market_index"] = df["market_index"].fillna(
        df["market_index"].median()
    )

    # ---------------------------------------------------------
    # Date features
    # ---------------------------------------------------------

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Cyclical date features
    df["month_sin"] = np.sin(
        2 * np.pi * df["month"] / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * df["month"] / 12
    )

    df["dow_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # ---------------------------------------------------------
    # Distance features
    # ---------------------------------------------------------

    df["distance_squared"] = df["distance"] ** 2

    df["distance_log"] = np.log1p(
        df["distance"]
    )

    # ---------------------------------------------------------
    # Geographic features
    # ---------------------------------------------------------

    df["lat_difference"] = (
        df["delivery_lat"] - df["pickup_lat"]
    )

    df["lon_difference"] = (
        df["delivery_lon"] - df["pickup_lon"]
    )

    df["geo_distance"] = np.sqrt(
        df["lat_difference"] ** 2
        + df["lon_difference"] ** 2
    )

    # ---------------------------------------------------------
    # Interaction features
    # ---------------------------------------------------------

    df["distance_x_quote"] = (
        df["distance"]
        * df["quote_signal"]
    )

    df["distance_x_market"] = (
        df["distance"]
        * df["market_index"]
    )

    df["weight_x_distance"] = (
        df["weight"]
        * df["distance"]
    )

    df["weight_per_distance"] = (
        df["weight"]
        / df["distance"]
    )

    df["quote_x_market"] = (
        df["quote_signal"]
        * df["market_index"]
    )

    # Remove identifier, raw date and target
    df = df.drop(
        columns=[
            "load_id",
            "date",
            "posted_rate",
        ],
        errors="ignore",
    )

    return df


def main() -> None:

    print(
        "\nSPOTTER — CATBOOST LOG-TARGET EXPERIMENT\n"
    )

    # ---------------------------------------------------------
    # Load data
    # ---------------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    print(f"Dataset: {df.shape}")

    # ---------------------------------------------------------
    # Temporal split
    # ---------------------------------------------------------

    train_df = df[
        df["date"] < "2025-10-01"
    ].copy()

    val_df = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print(
        f"Training rows:   {len(train_df):,}"
    )

    print(
        f"Validation rows: {len(val_df):,}"
    )

    # ---------------------------------------------------------
    # Target
    # ---------------------------------------------------------

    y_train = train_df["posted_rate"]
    y_val = val_df["posted_rate"]

    y_train_log = np.log1p(y_train)
    y_val_log = np.log1p(y_val)

    # ---------------------------------------------------------
    # Features
    # ---------------------------------------------------------

    X_train = build_features(train_df)
    X_val = build_features(val_df)

    print(
        f"Features: {X_train.shape[1]}"
    )

    # CatBoost categorical columns
    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
    ]

    categorical_indices = [
        X_train.columns.get_loc(column)
        for column in categorical_features
    ]

    print(
        "\nCategorical features:"
    )

    for column in categorical_features:
        print(f"  - {column}")

    # CatBoost requires categorical values
    # to contain no NaN.
    for column in categorical_features:
        X_train[column] = (
            X_train[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

        X_val[column] = (
            X_val[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    # ---------------------------------------------------------
    # CatBoost
    # ---------------------------------------------------------

    print(
        "\nTraining CatBoost..."
    )

    model = CatBoostRegressor(
        iterations=2500,
        learning_rate=0.035,
        depth=8,
        loss_function="RMSE",
        eval_metric="RMSE",
        l2_leaf_reg=5,
        random_seed=RANDOM_STATE,
        random_strength=1.0,
        bagging_temperature=1.0,
        od_type="Iter",
        od_wait=150,
        verbose=100,
        allow_writing_files=False,
    )

    model.fit(
        X_train,
        y_train_log,
        cat_features=categorical_indices,
        eval_set=(X_val, y_val_log),
        use_best_model=True,
    )

    # ---------------------------------------------------------
    # Predictions
    # ---------------------------------------------------------

    predictions_log = model.predict(
        X_val
    )

    predictions = np.expm1(
        predictions_log
    )

    predictions = np.maximum(
        predictions,
        0
    )

    # ---------------------------------------------------------
    # Metrics
    # ---------------------------------------------------------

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

    print(
        "\n" + "=" * 55
    )

    print(
        "CATBOOST RESULTS"
    )

    print(
        "=" * 55
    )

    print(
        f"MAE:  ${mae:.2f}"
    )

    print(
        f"RMSE: ${rmse:.2f}"
    )

    print(
        f"R²:    {r2:.4f}"
    )

    print(
        f"MAPE:  {mape:.2f}%"
    )

    print(
        f"Best iteration: "
        f"{model.get_best_iteration()}"
    )

    # ---------------------------------------------------------
    # Compare with champion
    # ---------------------------------------------------------

    print(
        "\nCURRENT CHAMPION — LOG-XGBOOST V2"
    )

    print(
        "MAE:  $125.16"
    )

    print(
        "RMSE: $650.93"
    )

    print(
        "R²:    0.8187"
    )

    print(
        "MAPE:  5.78%"
    )

    # ---------------------------------------------------------
    # Save model
    # ---------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR
        / "spotter_catboost_log_model.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    # ---------------------------------------------------------
    # Save metrics
    # ---------------------------------------------------------

    metrics = {
        "model": "CatBoost log-target",
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
        "best_iteration": int(
            model.get_best_iteration()
        ),
    }

    metrics_path = (
        MODEL_DIR
        / "catboost_log_metrics.json"
    )

    with open(
        metrics_path,
        "w"
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2
        )

    print(
        f"\nModel saved: {model_path}"
    )

    print(
        f"Metrics saved: {metrics_path}"
    )

    print(
        "\nExperiment completed successfully."
    )


if __name__ == "__main__":
    main()