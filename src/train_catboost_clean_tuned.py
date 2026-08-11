from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "train-test (1).csv"
MODEL_DIR = ROOT / "models" / "clean_tuned"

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

    df["date"] = pd.to_datetime(df["date"])

    # -----------------------------------------------------
    # Clean invalid values
    # -----------------------------------------------------

    df.loc[df["weight"] <= 0, "weight"] = np.nan

    # IMPORTANT:
    # For validation/development data, medians come ONLY
    # from the training period.
    if weight_median is None:
        weight_median = df["weight"].median()

    if market_median is None:
        market_median = df["market_index"].median()

    df["weight"] = df["weight"].fillna(weight_median)
    df["market_index"] = df["market_index"].fillna(
        market_median
    )

    # -----------------------------------------------------
    # Date features
    # -----------------------------------------------------

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Cyclical features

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

    # Protect against division by zero
    safe_distance = df["distance"].replace(
        0,
        np.nan
    )

    df["weight_per_distance"] = (
        df["weight"]
        / safe_distance
    )

    df["weight_per_distance"] = (
        df["weight_per_distance"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    df["quote_x_market"] = (
        df["quote_signal"]
        * df["market_index"]
    )

    # -----------------------------------------------------
    # Remove identifiers / target
    # -----------------------------------------------------

    df = df.drop(
        columns=[
            "load_id",
            "date",
            "posted_rate",
        ],
        errors="ignore",
    )

    return df, weight_median, market_median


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
        "SPOTTER — CLEAN TEMPORAL CATBOOST TUNING"
        "\n"
    )

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    df = pd.read_csv(DATA_PATH)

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

    print("\nTEMPORAL SPLIT")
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
    # Targets
    # -----------------------------------------------------

    y_train = train_df[
        "posted_rate"
    ]

    y_dev = dev_df[
        "posted_rate"
    ]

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

    print("\nTRAINING-ONLY IMPUTATION")

    print(
        f"Weight median:       "
        f"{weight_median:.4f}"
    )

    print(
        f"Market index median: "
        f"{market_median:.4f}"
    )

    print("\nFEATURES")
    print(
        f"Features: {X_train.shape[1]}"
    )

    # -----------------------------------------------------
    # Categorical columns
    # -----------------------------------------------------

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
    ]

    categorical_indices = [
        X_train.columns.get_loc(
            column
        )
        for column in categorical_features
    ]

    for column in categorical_features:

        X_train[column] = (
            X_train[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

        X_dev[column] = (
            X_dev[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    # -----------------------------------------------------
    # Log target
    # -----------------------------------------------------

    y_train_log = np.log1p(
        y_train
    )

    y_dev_log = np.log1p(
        y_dev
    )

    # -----------------------------------------------------
    # Hyperparameter experiments
    # -----------------------------------------------------

    experiments = [

        {
            "name": "catboost_a",
            "iterations": 2500,
            "learning_rate": 0.035,
            "depth": 7,
            "l2_leaf_reg": 5,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
        },

        {
            "name": "catboost_b",
            "iterations": 2500,
            "learning_rate": 0.025,
            "depth": 8,
            "l2_leaf_reg": 5,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
        },

        {
            "name": "catboost_c",
            "iterations": 3000,
            "learning_rate": 0.025,
            "depth": 9,
            "l2_leaf_reg": 7,
            "random_strength": 1.0,
            "bagging_temperature": 1.0,
        },

        {
            "name": "catboost_d",
            "iterations": 3000,
            "learning_rate": 0.02,
            "depth": 8,
            "l2_leaf_reg": 10,
            "random_strength": 0.5,
            "bagging_temperature": 1.0,
        },

        {
            "name": "catboost_e",
            "iterations": 3000,
            "learning_rate": 0.02,
            "depth": 9,
            "l2_leaf_reg": 10,
            "random_strength": 0.5,
            "bagging_temperature": 1.0,
        },

    ]

    results = []

    best_model = None
    best_result = None

    # -----------------------------------------------------
    # Run experiments
    # -----------------------------------------------------

    for experiment in experiments:

        print(
            "\n"
            + "=" * 65
        )

        print(
            f"EXPERIMENT: "
            f"{experiment['name']}"
        )

        print(
            f"depth={experiment['depth']} | "
            f"lr={experiment['learning_rate']} | "
            f"l2={experiment['l2_leaf_reg']} | "
            f"random_strength="
            f"{experiment['random_strength']}"
        )

        model = CatBoostRegressor(

            iterations=experiment[
                "iterations"
            ],

            learning_rate=experiment[
                "learning_rate"
            ],

            depth=experiment[
                "depth"
            ],

            loss_function="RMSE",

            eval_metric="RMSE",

            l2_leaf_reg=experiment[
                "l2_leaf_reg"
            ],

            random_seed=RANDOM_STATE,

            random_strength=experiment[
                "random_strength"
            ],

            bagging_temperature=experiment[
                "bagging_temperature"
            ],

            od_type="Iter",

            od_wait=150,

            verbose=200,

            allow_writing_files=False,
        )

        model.fit(

            X_train,

            y_train_log,

            cat_features=categorical_indices,

            eval_set=(
                X_dev,
                y_dev_log
            ),

            use_best_model=True,
        )

        # -------------------------------------------------
        # Predictions
        # -------------------------------------------------

        predictions_log = model.predict(
            X_dev
        )

        predictions = np.expm1(
            predictions_log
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
                model.get_best_iteration()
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
            f"{model.get_best_iteration()}"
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
    # Results table
    # -----------------------------------------------------

    results_df = pd.DataFrame(
        results
    )

    results_df = results_df.sort_values(
        "mae"
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "CATBOOST TUNING RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        results_df[
            [
                "name",
                "depth",
                "learning_rate",
                "l2_leaf_reg",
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
        + "=" * 70
    )

    print(
        "BEST CATBOOST MODEL"
    )

    print(
        "=" * 70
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
    # Save
    # -----------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model_path = (
        MODEL_DIR
        / "catboost_best.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "weight_median":
                weight_median,
            "market_median":
                market_median,
            "categorical_features":
                categorical_features,
        },
        model_path,
    )

    results_path = (
        MODEL_DIR
        / "catboost_tuning_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False
    )

    metrics_path = (
        MODEL_DIR
        / "catboost_best_metrics.json"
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