from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train-test (1).csv"

CATBOOST_MODEL_PATH = (
    ROOT / "models" / "clean_tuned" / "catboost_best.joblib"
)

XGB_MODEL_PATH = (
    ROOT / "models" / "clean_tuned" / "xgb_best.joblib"
)

OUTPUT_DIR = (
    ROOT / "models" / "clean_tuned" / "ensemble"
)


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def build_features(
    df: pd.DataFrame,
    weight_median: float,
    market_median: float,
) -> pd.DataFrame:

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # -----------------------------------------------------
    # Training-only imputation values
    # -----------------------------------------------------

    df.loc[df["weight"] <= 0, "weight"] = np.nan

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
    # Remove non-feature columns
    # -----------------------------------------------------

    df = df.drop(
        columns=[
            "load_id",
            "date",
            "posted_rate",
        ],
        errors="ignore",
    )

    return df


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(
    actual: pd.Series,
    predictions: np.ndarray,
) -> dict:

    actual_array = np.asarray(actual)
    predictions = np.asarray(predictions)

    mae = mean_absolute_error(
        actual_array,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual_array,
            predictions,
        )
    )

    r2 = r2_score(
        actual_array,
        predictions,
    )

    # Avoid division by zero
    mask = actual_array != 0

    mape = (
        np.mean(
            np.abs(
                (
                    actual_array[mask]
                    - predictions[mask]
                )
                / actual_array[mask]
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
# EXTRACT MODEL FROM JOBLIB
# =========================================================

def extract_catboost_model(obj):

    if isinstance(obj, dict):

        print(
            "CatBoost file type: dictionary bundle"
        )

        print(
            "CatBoost bundle keys:",
            list(obj.keys())
        )

        if "model" in obj:
            return obj["model"]

        if "catboost_model" in obj:
            return obj["catboost_model"]

        raise KeyError(
            "Could not find CatBoost model inside "
            f"bundle. Available keys: {list(obj.keys())}"
        )

    return obj


def extract_xgb_bundle(obj):

    if isinstance(obj, dict):

        print(
            "XGBoost file type: dictionary bundle"
        )

        print(
            "XGBoost bundle keys:",
            list(obj.keys())
        )

        if "model" not in obj:
            raise KeyError(
                "Could not find XGBoost model inside "
                f"bundle. Available keys: {list(obj.keys())}"
            )

        if "preprocessor" not in obj:
            raise KeyError(
                "Could not find XGBoost preprocessor inside "
                f"bundle. Available keys: {list(obj.keys())}"
            )

        return (
            obj["model"],
            obj["preprocessor"],
        )

    raise TypeError(
        "Expected XGBoost joblib file to contain "
        "a dictionary with model and preprocessor."
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "\nSPOTTER — CLEAN TUNED CATBOOST + "
        "XGBOOST ENSEMBLE\n"
    )

    # =====================================================
    # LOAD DATA
    # =====================================================

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(
        df["date"]
    )

    print(
        f"Dataset: {df.shape}"
    )

    # =====================================================
    # TEMPORAL SPLIT
    # =====================================================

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
        f"Training:     {len(train_df):,}"
    )

    print(
        f"Development:  {len(dev_df):,}"
    )

    print(
        f"FINAL TEST:   {len(test_df):,}"
    )

    # =====================================================
    # TRAINING-ONLY IMPUTATION
    # =====================================================

    weight_series = train_df["weight"].copy()

    weight_series = weight_series.mask(
        weight_series <= 0
    )

    weight_median = (
        weight_series.median()
    )

    market_median = (
        train_df["market_index"]
        .median()
    )

    print(
        "\nTRAINING-ONLY IMPUTATION"
    )

    print(
        f"Weight median:       {weight_median:.4f}"
    )

    print(
        f"Market index median: {market_median:.4f}"
    )

    # =====================================================
    # BUILD FEATURES
    # =====================================================

    print(
        "\nBuilding features..."
    )

    X_dev = build_features(
        dev_df,
        weight_median,
        market_median,
    )

    X_test = build_features(
        test_df,
        weight_median,
        market_median,
    )

    y_dev = dev_df["posted_rate"]

    y_test = test_df["posted_rate"]

    print(
        f"Feature count: {X_dev.shape[1]}"
    )

    # =====================================================
    # LOAD CATBOOST
    # =====================================================

    print(
        "\nLoading tuned CatBoost..."
    )

    catboost_bundle = joblib.load(
        CATBOOST_MODEL_PATH
    )

    catboost_model = extract_catboost_model(
        catboost_bundle
    )

    # =====================================================
    # LOAD XGBOOST
    # =====================================================

    print(
        "\nLoading tuned XGBoost..."
    )

    xgb_bundle = joblib.load(
        XGB_MODEL_PATH
    )

    xgb_model, xgb_preprocessor = (
        extract_xgb_bundle(
            xgb_bundle
        )
    )

    # =====================================================
    # CATBOOST PREDICTIONS
    # =====================================================

    print(
        "\nGenerating CatBoost predictions..."
    )

    X_dev_cat = X_dev.copy()
    X_test_cat = X_test.copy()

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
    ]

    for column in categorical_features:

        if column in X_dev_cat.columns:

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

    cat_dev_log = (
        catboost_model.predict(
            X_dev_cat
        )
    )

    cat_test_log = (
        catboost_model.predict(
            X_test_cat
        )
    )

    # CatBoost was trained on log target

    cat_dev_pred = np.maximum(
        np.expm1(cat_dev_log),
        0,
    )

    cat_test_pred = np.maximum(
        np.expm1(cat_test_log),
        0,
    )

    # =====================================================
    # XGBOOST PREDICTIONS
    # =====================================================

    print(
        "Generating XGBoost predictions..."
    )

    X_dev_xgb = (
        xgb_preprocessor.transform(
            X_dev
        )
    )

    X_test_xgb = (
        xgb_preprocessor.transform(
            X_test
        )
    )

    print(
        f"Encoded features: "
        f"{X_dev_xgb.shape[1]}"
    )

    xgb_dev_log = (
        xgb_model.predict(
            X_dev_xgb
        )
    )

    xgb_test_log = (
        xgb_model.predict(
            X_test_xgb
        )
    )

    # XGBoost was also trained on log target

    xgb_dev_pred = np.maximum(
        np.expm1(xgb_dev_log),
        0,
    )

    xgb_test_pred = np.maximum(
        np.expm1(xgb_test_log),
        0,
    )

    # =====================================================
    # INDIVIDUAL DEVELOPMENT RESULTS
    # =====================================================

    cat_dev_metrics = calculate_metrics(
        y_dev,
        cat_dev_pred,
    )

    xgb_dev_metrics = calculate_metrics(
        y_dev,
        xgb_dev_pred,
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "DEVELOPMENT SET INDIVIDUAL RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        "CatBoost   "
        f"MAE=${cat_dev_metrics['mae']:.2f}  "
        f"RMSE=${cat_dev_metrics['rmse']:.2f}  "
        f"R²={cat_dev_metrics['r2']:.4f}  "
        f"MAPE={cat_dev_metrics['mape']:.2f}%"
    )

    print(
        "Log-XGB    "
        f"MAE=${xgb_dev_metrics['mae']:.2f}  "
        f"RMSE=${xgb_dev_metrics['rmse']:.2f}  "
        f"R²={xgb_dev_metrics['r2']:.4f}  "
        f"MAPE={xgb_dev_metrics['mape']:.2f}%"
    )

    # =====================================================
    # WEIGHT SEARCH ON SEPTEMBER ONLY
    # =====================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "DEVELOPMENT ENSEMBLE WEIGHT SEARCH"
    )

    print(
        "September is used for selecting "
        "the ensemble weight."
    )

    print(
        "October remains completely locked."
    )

    print(
        "=" * 70
    )

    results = []

    weights = np.arange(
        0.00,
        1.001,
        0.01,
    )

    for cat_weight in weights:

        xgb_weight = (
            1.0 - cat_weight
        )

        ensemble_pred = (
            cat_weight * cat_dev_pred
            + xgb_weight * xgb_dev_pred
        )

        metrics = calculate_metrics(
            y_dev,
            ensemble_pred,
        )

        results.append(
            {
                "catboost_weight": float(
                    round(cat_weight, 2)
                ),
                "xgb_weight": float(
                    round(xgb_weight, 2)
                ),
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "r2": metrics["r2"],
                "mape": metrics["mape"],
            }
        )

        print(
            f"CatBoost={cat_weight:.2f} | "
            f"XGB={xgb_weight:.2f} | "
            f"MAE=${metrics['mae']:.2f} | "
            f"RMSE=${metrics['rmse']:.2f} | "
            f"MAPE={metrics['mape']:.2f}%"
        )

    results_df = pd.DataFrame(
        results
    )

    # =====================================================
    # SELECT WEIGHTS
    # =====================================================

    best_mae_row = (
        results_df.loc[
            results_df["mae"].idxmin()
        ]
    )

    best_rmse_row = (
        results_df.loc[
            results_df["rmse"].idxmin()
        ]
    )

    best_mape_row = (
        results_df.loc[
            results_df["mape"].idxmin()
        ]
    )

    # Primary selection criterion:
    # MAE, because rate prediction accuracy is
    # being optimized.

    locked_cat_weight = float(
        best_mae_row[
            "catboost_weight"
        ]
    )

    locked_xgb_weight = float(
        best_mae_row[
            "xgb_weight"
        ]
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "BEST DEVELOPMENT WEIGHTS"
    )

    print(
        "=" * 70
    )

    print(
        "BEST MAE:"
    )

    print(
        f"CatBoost={best_mae_row['catboost_weight']:.2f} | "
        f"XGB={best_mae_row['xgb_weight']:.2f} | "
        f"MAE=${best_mae_row['mae']:.2f} | "
        f"RMSE=${best_mae_row['rmse']:.2f} | "
        f"MAPE={best_mae_row['mape']:.2f}%"
    )

    print(
        "\nBEST RMSE:"
    )

    print(
        f"CatBoost={best_rmse_row['catboost_weight']:.2f} | "
        f"XGB={best_rmse_row['xgb_weight']:.2f} | "
        f"RMSE=${best_rmse_row['rmse']:.2f} | "
        f"MAE=${best_rmse_row['mae']:.2f}"
    )

    print(
        "\nBEST MAPE:"
    )

    print(
        f"CatBoost={best_mape_row['catboost_weight']:.2f} | "
        f"XGB={best_mape_row['xgb_weight']:.2f} | "
        f"MAPE={best_mape_row['mape']:.2f}% | "
        f"MAE=${best_mape_row['mae']:.2f}"
    )

    print(
        "\nLOCKED WEIGHTS:"
    )

    print(
        f"CatBoost={locked_cat_weight:.2f} | "
        f"XGB={locked_xgb_weight:.2f}"
    )

    # =====================================================
    # FINAL OCTOBER TEST
    # =====================================================

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FINAL OCTOBER TEST"
    )

    print(
        "=" * 70
    )

    print(
        "October was NOT used to select "
        "the ensemble weight."
    )

    final_prediction = (
        locked_cat_weight * cat_test_pred
        + locked_xgb_weight * xgb_test_pred
    )

    final_metrics = calculate_metrics(
        y_test,
        final_prediction,
    )

    cat_test_metrics = calculate_metrics(
        y_test,
        cat_test_pred,
    )

    xgb_test_metrics = calculate_metrics(
        y_test,
        xgb_test_pred,
    )

    print(
        "\nFINAL ENSEMBLE:"
    )

    print(
        f"MAE:  ${final_metrics['mae']:.2f}"
    )

    print(
        f"RMSE: ${final_metrics['rmse']:.2f}"
    )

    print(
        f"R²:   {final_metrics['r2']:.4f}"
    )

    print(
        f"MAPE: {final_metrics['mape']:.2f}%"
    )

    print(
        "\nINDIVIDUAL OCTOBER RESULTS:"
    )

    print(
        "CatBoost   "
        f"MAE=${cat_test_metrics['mae']:.2f}  "
        f"RMSE=${cat_test_metrics['rmse']:.2f}  "
        f"R²={cat_test_metrics['r2']:.4f}  "
        f"MAPE={cat_test_metrics['mape']:.2f}%"
    )

    print(
        "Log-XGB    "
        f"MAE=${xgb_test_metrics['mae']:.2f}  "
        f"RMSE=${xgb_test_metrics['rmse']:.2f}  "
        f"R²={xgb_test_metrics['r2']:.4f}  "
        f"MAPE={xgb_test_metrics['mape']:.2f}%"
    )

    # =====================================================
    # SAVE OUTPUTS
    # =====================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Weight search

    results_path = (
        OUTPUT_DIR
        / "weight_search_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
    )

    # Final predictions

    predictions_df = pd.DataFrame(
        {
            "load_id": test_df["load_id"].values,
            "actual_rate": y_test.values,
            "catboost_prediction": cat_test_pred,
            "xgb_prediction": xgb_test_pred,
            "ensemble_prediction": final_prediction,
            "absolute_error": np.abs(
                y_test.values
                - final_prediction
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

    # Metrics

    metrics_output = {
        "model": (
            "Clean Tuned CatBoost + "
            "XGBoost Ensemble"
        ),
        "catboost_weight": (
            locked_cat_weight
        ),
        "xgb_weight": (
            locked_xgb_weight
        ),
        "development": {
            "mae": float(
                best_mae_row["mae"]
            ),
            "rmse": float(
                best_mae_row["rmse"]
            ),
            "mape": float(
                best_mae_row["mape"]
            ),
        },
        "october_final_test": final_metrics,
        "october_individual": {
            "catboost": cat_test_metrics,
            "xgboost": xgb_test_metrics,
        },
        "data_split": {
            "training_rows": len(
                train_df
            ),
            "development_rows": len(
                dev_df
            ),
            "final_test_rows": len(
                test_df
            ),
        },
        "october_used_for_weight_selection": False,
    }

    metrics_path = (
        OUTPUT_DIR
        / "ensemble_metrics.json"
    )

    with open(
        metrics_path,
        "w",
    ) as f:

        json.dump(
            metrics_output,
            f,
            indent=2,
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "FILES SAVED"
    )

    print(
        "=" * 70
    )

    print(
        f"Weight search: {results_path}"
    )

    print(
        f"Predictions:   {predictions_path}"
    )

    print(
        f"Metrics:       {metrics_path}"
    )

    print(
        "\nExperiment completed successfully."
    )


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()