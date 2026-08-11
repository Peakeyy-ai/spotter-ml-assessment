from __future__ import annotations

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.preprocessing import OneHotEncoder


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train-test (1).csv"
OUTPUT_DIR = ROOT / "models" / "clean_experiment"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    # Medians must come from TRAINING data only.
    if weight_median is None:
        weight_median = df["weight"].median()

    if market_median is None:
        market_median = df["market_index"].median()

    df["weight"] = df["weight"].fillna(weight_median)
    df["market_index"] = df["market_index"].fillna(market_median)

    # -----------------------------------------------------
    # Date features
    # -----------------------------------------------------

    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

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

    df["distance_squared"] = df["distance"] ** 2

    df["distance_log"] = np.log1p(
        np.maximum(df["distance"], 0)
    )

    # -----------------------------------------------------
    # Geographic features
    # -----------------------------------------------------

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

    safe_distance = df["distance"].replace(0, np.nan)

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
    # Remove identifier/date/target
    # -----------------------------------------------------

    return df.drop(
        columns=[
            "load_id",
            "date",
            "posted_rate",
        ],
        errors="ignore",
    )


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(
    y_true,
    predictions,
):
    predictions = np.maximum(
        np.asarray(predictions),
        0,
    )

    y_true = np.asarray(y_true)

    mae = mean_absolute_error(
        y_true,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions,
        )
    )

    r2 = r2_score(
        y_true,
        predictions,
    )

    nonzero = y_true != 0

    mape = (
        np.mean(
            np.abs(
                (
                    y_true[nonzero]
                    - predictions[nonzero]
                )
                / y_true[nonzero]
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

    print("\n")
    print("=" * 70)
    print("SPOTTER — CLEAN TEMPORAL MODEL SELECTION")
    print("=" * 70)

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    print(f"\nDataset: {df.shape}")

    # -----------------------------------------------------
    # STRICT TEMPORAL SPLIT
    # -----------------------------------------------------

    train_df = df[
        df["date"] < "2025-09-01"
    ].copy()

    development_df = df[
        (df["date"] >= "2025-09-01")
        & (df["date"] < "2025-10-01")
    ].copy()

    test_df = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print("\nTEMPORAL SPLIT")
    print("-" * 50)

    print(
        f"Training:     {len(train_df):,} "
        f"(Jan-Aug)"
    )

    print(
        f"Development:  {len(development_df):,} "
        f"(September)"
    )

    print(
        f"FINAL TEST:   {len(test_df):,} "
        f"(October)"
    )

    # -----------------------------------------------------
    # Training-only preprocessing statistics
    # -----------------------------------------------------

    training_weight = train_df["weight"].copy()

    training_weight.loc[
        training_weight <= 0
    ] = np.nan

    weight_median = training_weight.median()

    market_median = train_df[
        "market_index"
    ].median()

    print("\nTRAINING-ONLY IMPUTATION")
    print("-" * 50)

    print(
        f"Weight median:       {weight_median:.4f}"
    )

    print(
        f"Market index median: {market_median:.4f}"
    )

    # =====================================================
    # BUILD FEATURES
    # =====================================================

    X_train = build_features(
        train_df,
        weight_median,
        market_median,
    )

    X_dev = build_features(
        development_df,
        weight_median,
        market_median,
    )

    X_test = build_features(
        test_df,
        weight_median,
        market_median,
    )

    y_train = train_df["posted_rate"]
    y_dev = development_df["posted_rate"]
    y_test = test_df["posted_rate"]

    y_train_log = np.log1p(y_train)
    y_dev_log = np.log1p(y_dev)

    print("\nFEATURES")
    print("-" * 50)

    print(
        f"Raw engineered features: {X_train.shape[1]}"
    )

    # =====================================================
    # XGBOOST
    # =====================================================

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

    X_train_xgb = preprocessor.fit_transform(
        X_train
    )

    X_dev_xgb = preprocessor.transform(
        X_dev
    )

    X_test_xgb = preprocessor.transform(
        X_test
    )

    print(
        f"XGBoost encoded features: "
        f"{X_train_xgb.shape[1]}"
    )

    print("\n")
    print("=" * 70)
    print("TRAINING LOG-XGBOOST V2")
    print("=" * 70)

    xgb_model = xgb.XGBRegressor(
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

    xgb_model.fit(
        X_train_xgb,
        y_train_log,
        eval_set=[
            (
                X_dev_xgb,
                y_dev_log,
            )
        ],
        verbose=100,
    )

    xgb_dev_pred = np.expm1(
        xgb_model.predict(X_dev_xgb)
    )

    xgb_test_pred = np.expm1(
        xgb_model.predict(X_test_xgb)
    )

    xgb_dev_metrics = calculate_metrics(
        y_dev,
        xgb_dev_pred,
    )

    xgb_test_metrics = calculate_metrics(
        y_test,
        xgb_test_pred,
    )

    # =====================================================
    # CATBOOST
    # =====================================================

    print("\n")
    print("=" * 70)
    print("TRAINING CATBOOST")
    print("=" * 70)

    X_train_cat = X_train.copy()
    X_dev_cat = X_dev.copy()
    X_test_cat = X_test.copy()

    categorical_indices = [
        X_train_cat.columns.get_loc(
            column
        )
        for column in categorical
    ]

    for column in categorical:

        X_train_cat[column] = (
            X_train_cat[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

        X_dev_cat[column] = (
            X_dev_cat[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

        X_test_cat[column] = (
            X_test_cat[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    cat_model = CatBoostRegressor(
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

    cat_model.fit(
        X_train_cat,
        y_train_log,
        cat_features=categorical_indices,
        eval_set=(
            X_dev_cat,
            y_dev_log,
        ),
        use_best_model=True,
    )

    cat_dev_pred = np.expm1(
        cat_model.predict(X_dev_cat)
    )

    cat_test_pred = np.expm1(
        cat_model.predict(X_test_cat)
    )

    cat_dev_metrics = calculate_metrics(
        y_dev,
        cat_dev_pred,
    )

    cat_test_metrics = calculate_metrics(
        y_test,
        cat_test_pred,
    )

    # =====================================================
    # DEVELOPMENT RESULTS
    # =====================================================

    print("\n")
    print("=" * 70)
    print("SEPTEMBER DEVELOPMENT RESULTS")
    print("=" * 70)

    print(
        f"CatBoost   "
        f"MAE=${cat_dev_metrics['mae']:.2f}  "
        f"RMSE=${cat_dev_metrics['rmse']:.2f}  "
        f"R²={cat_dev_metrics['r2']:.4f}  "
        f"MAPE={cat_dev_metrics['mape']:.2f}%"
    )

    print(
        f"Log-XGB V2 "
        f"MAE=${xgb_dev_metrics['mae']:.2f}  "
        f"RMSE=${xgb_dev_metrics['rmse']:.2f}  "
        f"R²={xgb_dev_metrics['r2']:.4f}  "
        f"MAPE={xgb_dev_metrics['mape']:.2f}%"
    )

    # =====================================================
    # ENSEMBLE WEIGHT SEARCH
    # =====================================================

    print("\n")
    print("=" * 70)
    print("SELECTING ENSEMBLE WEIGHT USING SEPTEMBER ONLY")
    print("=" * 70)

    results = []

    for cat_weight in np.arange(
        0.00,
        1.001,
        0.01,
    ):

        xgb_weight = 1.0 - cat_weight

        ensemble_dev = (
            cat_weight * cat_dev_pred
            + xgb_weight * xgb_dev_pred
        )

        metrics = calculate_metrics(
            y_dev,
            ensemble_dev,
        )

        results.append(
            {
                "catboost_weight": round(
                    float(cat_weight),
                    2,
                ),
                "xgb_weight": round(
                    float(xgb_weight),
                    2,
                ),
                **metrics,
            }
        )

    results_df = pd.DataFrame(results)

    best_mae_row = results_df.loc[
        results_df["mae"].idxmin()
    ]

    best_rmse_row = results_df.loc[
        results_df["rmse"].idxmin()
    ]

    best_mape_row = results_df.loc[
        results_df["mape"].idxmin()
    ]

    print("\nBEST SEPTEMBER WEIGHTS")

    print(
        f"MAE:  CatBoost="
        f"{best_mae_row['catboost_weight']:.2f} "
        f"| XGB="
        f"{best_mae_row['xgb_weight']:.2f} "
        f"| MAE="
        f"${best_mae_row['mae']:.2f}"
    )

    print(
        f"RMSE: CatBoost="
        f"{best_rmse_row['catboost_weight']:.2f} "
        f"| XGB="
        f"{best_rmse_row['xgb_weight']:.2f} "
        f"| RMSE="
        f"${best_rmse_row['rmse']:.2f}"
    )

    print(
        f"MAPE: CatBoost="
        f"{best_mape_row['catboost_weight']:.2f} "
        f"| XGB="
        f"{best_mape_row['xgb_weight']:.2f} "
        f"| MAPE="
        f"{best_mape_row['mape']:.2f}%"
    )

    # Use MAE as primary business selection metric.
    selected_cat_weight = float(
        best_mae_row["catboost_weight"]
    )

    selected_xgb_weight = 1.0 - selected_cat_weight

    # =====================================================
    # FINAL OCTOBER TEST
    # =====================================================

    print("\n")
    print("=" * 70)
    print("FINAL OCTOBER TEST")
    print("=" * 70)

    print(
        f"LOCKED WEIGHTS: "
        f"CatBoost={selected_cat_weight:.2f} "
        f"| XGB={selected_xgb_weight:.2f}"
    )

    # IMPORTANT:
    # These weights were selected using September only.

    final_ensemble = (
        selected_cat_weight * cat_test_pred
        + selected_xgb_weight * xgb_test_pred
    )

    final_metrics = calculate_metrics(
        y_test,
        final_ensemble,
    )

    print("\nFINAL OCTOBER RESULTS")

    print(
        f"MAE:  ${final_metrics['mae']:.2f}"
    )

    print(
        f"RMSE: ${final_metrics['rmse']:.2f}"
    )

    print(
        f"R²:    {final_metrics['r2']:.4f}"
    )

    print(
        f"MAPE:  {final_metrics['mape']:.2f}%"
    )

    # Individual October models too.

    print("\nINDIVIDUAL OCTOBER RESULTS")

    print(
        f"CatBoost   "
        f"MAE=${cat_test_metrics['mae']:.2f}  "
        f"RMSE=${cat_test_metrics['rmse']:.2f}  "
        f"R²={cat_test_metrics['r2']:.4f}  "
        f"MAPE={cat_test_metrics['mape']:.2f}%"
    )

    print(
        f"Log-XGB V2 "
        f"MAE=${xgb_test_metrics['mae']:.2f}  "
        f"RMSE=${xgb_test_metrics['rmse']:.2f}  "
        f"R²={xgb_test_metrics['r2']:.4f}  "
        f"MAPE={xgb_test_metrics['mape']:.2f}%"
    )

    # =====================================================
    # SAVE PREDICTIONS
    # =====================================================

    predictions_df = pd.DataFrame(
        {
            "load_id": test_df["load_id"].values,
            "actual_rate": y_test.values,
            "catboost_prediction": cat_test_pred,
            "xgb_prediction": xgb_test_pred,
            "ensemble_prediction": final_ensemble,
            "absolute_error": np.abs(
                y_test.values
                - final_ensemble
            ),
        }
    )

    predictions_path = (
        OUTPUT_DIR
        / "october_final_predictions.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
    )

    # =====================================================
    # SAVE EXPERIMENT RESULTS
    # =====================================================

    results_df.to_csv(
        OUTPUT_DIR
        / "september_ensemble_search.csv",
        index=False,
    )

    experiment = {
        "experiment": (
            "Clean temporal model selection"
        ),
        "training_period": (
            "2025-01-01 to 2025-08-31"
        ),
        "development_period": (
            "2025-09-01 to 2025-09-30"
        ),
        "final_test_period": (
            "2025-10-01 to 2025-10-31"
        ),
        "selected_metric": "MAE",
        "selected_catboost_weight": (
            selected_cat_weight
        ),
        "selected_xgb_weight": (
            selected_xgb_weight
        ),
        "development": {
            "catboost": cat_dev_metrics,
            "xgboost": xgb_dev_metrics,
        },
        "final_test": {
            "catboost": cat_test_metrics,
            "xgboost": xgb_test_metrics,
            "ensemble": final_metrics,
        },
        "xgb_best_iteration": int(
            xgb_model.best_iteration
        ),
        "catboost_best_iteration": int(
            cat_model.get_best_iteration()
        ),
    }

    with open(
        OUTPUT_DIR / "clean_experiment_metrics.json",
        "w",
    ) as f:
        json.dump(
            experiment,
            f,
            indent=2,
        )

    # =====================================================
    # SAVE MODELS
    # =====================================================

    joblib.dump(
        {
            "model": xgb_model,
            "preprocessor": preprocessor,
            "weight_median": weight_median,
            "market_median": market_median,
        },
        OUTPUT_DIR
        / "xgb_log_v2_clean.joblib",
    )

    joblib.dump(
        {
            "model": cat_model,
            "weight_median": weight_median,
            "market_median": market_median,
        },
        OUTPUT_DIR
        / "catboost_log_clean.joblib",
    )

    print("\n")
    print("=" * 70)
    print("CLEAN EXPERIMENT COMPLETED")
    print("=" * 70)

    print(
        f"\nPredictions saved: "
        f"{predictions_path}"
    )

    print(
        f"Results saved: "
        f"{OUTPUT_DIR}"
    )

    print(
        "\nOctober was NOT used to select "
        "the ensemble weight."
    )


if __name__ == "__main__":
    main()