from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    ROOT / "data" / "train-test (1).csv"
)

MODEL_DIR = (
    ROOT / "models" / "clean_tuned"
)

RANDOM_STATE = 42


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def build_features(
    df: pd.DataFrame,
    weight_median: float | None = None,
    market_median: float | None = None,
):

    df = df.copy()

    df["date"] = pd.to_datetime(
        df["date"]
    )

    # -----------------------------------------------------
    # Clean invalid values
    # -----------------------------------------------------

    df.loc[
        df["weight"] <= 0,
        "weight"
    ] = np.nan

    if weight_median is None:
        weight_median = (
            df["weight"].median()
        )

    if market_median is None:
        market_median = (
            df["market_index"].median()
        )

    df["weight"] = (
        df["weight"]
        .fillna(weight_median)
    )

    df["market_index"] = (
        df["market_index"]
        .fillna(market_median)
    )

    # -----------------------------------------------------
    # Date features
    # -----------------------------------------------------

    df["month"] = (
        df["date"].dt.month
    )

    df["day"] = (
        df["date"].dt.day
    )

    df["day_of_week"] = (
        df["date"].dt.dayofweek
    )

    df["day_of_year"] = (
        df["date"].dt.dayofyear
    )

    # -----------------------------------------------------
    # Cyclical features
    # -----------------------------------------------------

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

    # -----------------------------------------------------
    # Distance features
    # -----------------------------------------------------

    df["distance_squared"] = (
        df["distance"] ** 2
    )

    df["distance_log"] = np.log1p(
        df["distance"]
    )

    # -----------------------------------------------------
    # Geographic features
    # -----------------------------------------------------

    df["lat_difference"] = (
        df["delivery_lat"]
        - df["pickup_lat"]
    )

    df["lon_difference"] = (
        df["delivery_lon"]
        - df["pickup_lon"]
    )

    df["geo_distance"] = np.sqrt(
        df["lat_difference"] ** 2
        + df["lon_difference"] ** 2
    )

    # -----------------------------------------------------
    # Interaction features
    # -----------------------------------------------------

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

    safe_distance = (
        df["distance"]
        .replace(0, np.nan)
    )

    df["weight_per_distance"] = (
        df["weight"]
        / safe_distance
    )

    df["weight_per_distance"] = (
        df["weight_per_distance"]
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0)
    )

    df["quote_x_market"] = (
        df["quote_signal"]
        * df["market_index"]
    )

    # -----------------------------------------------------
    # Remove identifier / date / target
    # -----------------------------------------------------

    df = df.drop(
        columns=[
            "load_id",
            "date",
            "posted_rate",
        ],
        errors="ignore",
    )

    return (
        df,
        weight_median,
        market_median,
    )


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(
    y_true,
    predictions,
):

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    r2 = r2_score(
        y_true,
        predictions
    )

    mape = (
        np.mean(
            np.abs(
                (y_true - predictions)
                / y_true
            )
        )
        * 100
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "\n"
        "SPOTTER — CLEAN TEMPORAL XGBOOST TUNING"
        "\n"
    )

    # -----------------------------------------------------
    # Load
    # -----------------------------------------------------

    df = pd.read_csv(
        DATA_PATH
    )

    df["date"] = pd.to_datetime(
        df["date"]
    )

    print(
        f"Dataset: {df.shape}"
    )

    # -----------------------------------------------------
    # Temporal split
    # -----------------------------------------------------

    train_df = df[
        df["date"] < "2025-09-01"
    ].copy()

    dev_df = df[
        (df["date"] >= "2025-09-01")
        & (df["date"] < "2025-10-01")
    ].copy()

    test_df = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print(
        "\nTEMPORAL SPLIT"
    )

    print(
        f"Training:     {len(train_df):,} "
        "(Jan-Aug)"
    )

    print(
        f"Development:  {len(dev_df):,} "
        "(September)"
    )

    print(
        f"FINAL TEST:   {len(test_df):,} "
        "(October — UNUSED)"
    )

    # -----------------------------------------------------
    # Target
    # -----------------------------------------------------

    y_train = train_df[
        "posted_rate"
    ]

    y_dev = dev_df[
        "posted_rate"
    ]

    y_train_log = np.log1p(
        y_train
    )

    y_dev_log = np.log1p(
        y_dev
    )

    # -----------------------------------------------------
    # Features
    # -----------------------------------------------------

    X_train, weight_median, market_median = (
        build_features(train_df)
    )

    X_dev, _, _ = build_features(
        dev_df,
        weight_median=weight_median,
        market_median=market_median,
    )

    print(
        "\nTRAINING-ONLY IMPUTATION"
    )

    print(
        f"Weight median:       "
        f"{weight_median:.4f}"
    )

    print(
        f"Market index median: "
        f"{market_median:.4f}"
    )

    # -----------------------------------------------------
    # Encoding
    # -----------------------------------------------------

    categorical = [
        "pickup",
        "delivery",
        "equipment",
    ]

    numeric = [
        column
        for column in X_train.columns
        if column not in categorical
    ]

    preprocessor = (
        ColumnTransformer(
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
    )

    X_train_encoded = (
        preprocessor.fit_transform(
            X_train
        )
    )

    X_dev_encoded = (
        preprocessor.transform(
            X_dev
        )
    )

    print(
        "\nFEATURES"
    )

    print(
        f"Raw features: "
        f"{X_train.shape[1]}"
    )

    print(
        f"Encoded features: "
        f"{X_train_encoded.shape[1]}"
    )

    # -----------------------------------------------------
    # XGBoost experiments
    # -----------------------------------------------------

    experiments = [

        {
            "name": "xgb_a",
            "n_estimators": 3000,
            "learning_rate": 0.025,
            "max_depth": 5,
            "min_child_weight": 3,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "gamma": 0.0,
            "reg_alpha": 0.02,
            "reg_lambda": 1.0,
        },

        {
            "name": "xgb_b",
            "n_estimators": 3000,
            "learning_rate": 0.02,
            "max_depth": 6,
            "min_child_weight": 3,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "gamma": 0.0,
            "reg_alpha": 0.02,
            "reg_lambda": 1.0,
        },

        {
            "name": "xgb_c",
            "n_estimators": 3000,
            "learning_rate": 0.02,
            "max_depth": 7,
            "min_child_weight": 3,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "gamma": 0.0,
            "reg_alpha": 0.02,
            "reg_lambda": 1.0,
        },

        {
            "name": "xgb_d",
            "n_estimators": 3500,
            "learning_rate": 0.02,
            "max_depth": 6,
            "min_child_weight": 5,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "gamma": 0.05,
            "reg_alpha": 0.05,
            "reg_lambda": 1.5,
        },

        {
            "name": "xgb_e",
            "n_estimators": 3500,
            "learning_rate": 0.015,
            "max_depth": 7,
            "min_child_weight": 5,
            "subsample": 0.90,
            "colsample_bytree": 0.90,
            "gamma": 0.05,
            "reg_alpha": 0.05,
            "reg_lambda": 1.5,
        },

    ]

    results = []

    best_model = None
    best_result = None

    # -----------------------------------------------------
    # Experiments
    # -----------------------------------------------------

    for experiment in experiments:

        print(
            "\n"
            + "=" * 70
        )

        print(
            f"EXPERIMENT: "
            f"{experiment['name']}"
        )

        print(
            f"depth={experiment['max_depth']} | "
            f"lr={experiment['learning_rate']} | "
            f"min_child="
            f"{experiment['min_child_weight']} | "
            f"subsample="
            f"{experiment['subsample']}"
        )

        model = xgb.XGBRegressor(

            n_estimators=experiment[
                "n_estimators"
            ],

            learning_rate=experiment[
                "learning_rate"
            ],

            max_depth=experiment[
                "max_depth"
            ],

            min_child_weight=experiment[
                "min_child_weight"
            ],

            subsample=experiment[
                "subsample"
            ],

            colsample_bytree=experiment[
                "colsample_bytree"
            ],

            gamma=experiment[
                "gamma"
            ],

            reg_alpha=experiment[
                "reg_alpha"
            ],

            reg_lambda=experiment[
                "reg_lambda"
            ],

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
                (
                    X_dev_encoded,
                    y_dev_log
                )
            ],
            verbose=200,
        )

        # -------------------------------------------------
        # Predictions
        # -------------------------------------------------

        predictions = np.expm1(
            model.predict(
                X_dev_encoded
            )
        )

        predictions = np.maximum(
            predictions,
            0
        )

        metrics = calculate_metrics(
            y_dev,
            predictions
        )

        result = {
            **experiment,
            **metrics,
            "best_iteration": int(
                model.best_iteration
            ),
        }

        results.append(result)

        print(
            "\nRESULT"
        )

        print(
            f"MAE:  ${metrics['mae']:.2f}"
        )

        print(
            f"RMSE: ${metrics['rmse']:.2f}"
        )

        print(
            f"R²:   {metrics['r2']:.4f}"
        )

        print(
            f"MAPE: {metrics['mape']:.2f}%"
        )

        print(
            f"Best iteration: "
            f"{model.best_iteration}"
        )

        # -------------------------------------------------
        # Select by September MAE
        # -------------------------------------------------

        if (
            best_result is None
            or metrics["mae"]
            < best_result["mae"]
        ):

            best_model = model
            best_result = result

            print(
                "\nNEW BEST MODEL"
            )

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        "mae"
    )

    print(
        "\n"
        + "=" * 75
    )

    print(
        "XGBOOST TUNING RESULTS"
    )

    print(
        "=" * 75
    )

    print(
        results_df[
            [
                "name",
                "max_depth",
                "learning_rate",
                "min_child_weight",
                "subsample",
                "colsample_bytree",
                "reg_alpha",
                "reg_lambda",
                "mae",
                "rmse",
                "r2",
                "mape",
                "best_iteration",
            ]
        ].to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # Best model
    # -----------------------------------------------------

    print(
        "\n"
        + "=" * 75
    )

    print(
        "BEST XGBOOST MODEL"
    )

    print(
        "=" * 75
    )

    print(
        f"Experiment: "
        f"{best_result['name']}"
    )

    print(
        f"MAE:  "
        f"${best_result['mae']:.2f}"
    )

    print(
        f"RMSE: "
        f"${best_result['rmse']:.2f}"
    )

    print(
        f"R²:   "
        f"{best_result['r2']:.4f}"
    )

    print(
        f"MAPE: "
        f"{best_result['mape']:.2f}%"
    )

    print(
        f"Best iteration: "
        f"{best_result['best_iteration']}"
    )

    # -----------------------------------------------------
    # Save model
    # -----------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR
        / "xgb_best.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "preprocessor": preprocessor,
            "weight_median": weight_median,
            "market_median": market_median,
            "categorical": categorical,
            "numeric": numeric,
        },
        model_path,
    )

    # -----------------------------------------------------
    # Save results
    # -----------------------------------------------------

    results_path = (
        MODEL_DIR
        / "xgb_tuning_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    metrics_path = (
        MODEL_DIR
        / "xgb_best_metrics.json"
    )

    with open(
        metrics_path,
        "w"
    ) as f:

        json.dump(
            best_result,
            f,
            indent=2
        )

    print(
        f"\nBest model saved: "
        f"{model_path}"
    )

    print(
        f"Results saved: "
        f"{results_path}"
    )

    print(
        f"Metrics saved: "
        f"{metrics_path}"
    )

    print(
        "\nOctober was NOT used "
        "during tuning."
    )

    print(
        "\nExperiment completed successfully."
    )


if __name__ == "__main__":
    main()