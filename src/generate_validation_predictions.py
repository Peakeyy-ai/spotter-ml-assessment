from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

VALIDATION_PATH = ROOT / "data" / "validation copy.csv"

CATBOOST_MODEL_PATH = (
    ROOT / "models" / "clean_tuned" / "catboost_best.joblib"
)

XGB_MODEL_PATH = (
    ROOT / "models" / "clean_tuned" / "xgb_best.joblib"
)

OUTPUT_PATH = ROOT / "validation_predictions.csv"


# =========================================================
# LOCKED ENSEMBLE WEIGHTS
# =========================================================

CATBOOST_WEIGHT = 0.74
XGB_WEIGHT = 0.26


# =========================================================
# TRAINING-ONLY IMPUTATION VALUES
#
# These are the values obtained from the training period
# used by our locked ensemble:
#
# Weight median       = 31467.0
# Market index median = 1.12
# =========================================================

WEIGHT_MEDIAN = 31467.0
MARKET_MEDIAN = 1.12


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
    # Training-only imputation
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

    safe_distance = df["distance"].replace(
        0,
        np.nan,
    )

    df["weight_per_distance"] = (
        df["weight"]
        / safe_distance
    )

    df["weight_per_distance"] = (
        df["weight_per_distance"]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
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
# EXTRACT CATBOOST MODEL
# =========================================================

def extract_catboost_model(obj):

    if isinstance(obj, dict):

        print(
            "CatBoost file type: dictionary bundle"
        )

        print(
            "CatBoost bundle keys:",
            list(obj.keys()),
        )

        if "model" in obj:
            return obj["model"]

        if "catboost_model" in obj:
            return obj["catboost_model"]

        raise KeyError(
            "Could not find CatBoost model inside bundle. "
            f"Available keys: {list(obj.keys())}"
        )

    return obj


# =========================================================
# EXTRACT XGBOOST MODEL + PREPROCESSOR
# =========================================================

def extract_xgb_bundle(obj):

    if not isinstance(obj, dict):

        raise TypeError(
            "Expected XGBoost joblib file to contain "
            "a dictionary bundle."
        )

    print(
        "XGBoost file type: dictionary bundle"
    )

    print(
        "XGBoost bundle keys:",
        list(obj.keys()),
    )

    if "model" not in obj:

        raise KeyError(
            "Could not find XGBoost model inside bundle."
        )

    if "preprocessor" not in obj:

        raise KeyError(
            "Could not find XGBoost preprocessor inside bundle."
        )

    return (
        obj["model"],
        obj["preprocessor"],
    )


# =========================================================
# MAIN
# =========================================================

def main():

    print(
        "\n"
        + "=" * 70
    )

    print(
        "SPOTTER — FINAL VALIDATION PREDICTIONS"
    )

    print(
        "=" * 70
    )

    # -----------------------------------------------------
    # LOAD VALIDATION DATA
    # -----------------------------------------------------

    print(
        "\nLoading validation data..."
    )

    validation_df = pd.read_csv(
        VALIDATION_PATH
    )

    validation_df["date"] = pd.to_datetime(
        validation_df["date"]
    )

    print(
        f"Validation rows: {len(validation_df):,}"
    )

    # -----------------------------------------------------
    # BASIC VALIDATION
    # -----------------------------------------------------

    expected_rows = 12_000

    if len(validation_df) != expected_rows:

        raise ValueError(
            f"Expected {expected_rows:,} validation rows, "
            f"but found {len(validation_df):,}"
        )

    if validation_df["load_id"].isna().any():

        raise ValueError(
            "Validation data contains missing load_id values."
        )

    if validation_df["load_id"].duplicated().any():

        raise ValueError(
            "Validation data contains duplicate load_id values."
        )

    # -----------------------------------------------------
    # BUILD FEATURES
    # -----------------------------------------------------

    print(
        "\nBuilding features..."
    )

    X_validation = build_features(
        validation_df,
        WEIGHT_MEDIAN,
        MARKET_MEDIAN,
    )

    print(
        f"Raw engineered features: "
        f"{X_validation.shape[1]}"
    )

    # -----------------------------------------------------
    # LOAD CATBOOST
    # -----------------------------------------------------

    print(
        "\nLoading CatBoost..."
    )

    catboost_bundle = joblib.load(
        CATBOOST_MODEL_PATH
    )

    catboost_model = extract_catboost_model(
        catboost_bundle
    )

    # -----------------------------------------------------
    # LOAD XGBOOST
    # -----------------------------------------------------

    print(
        "\nLoading XGBoost..."
    )

    xgb_bundle = joblib.load(
        XGB_MODEL_PATH
    )

    (
        xgb_model,
        xgb_preprocessor,
    ) = extract_xgb_bundle(
        xgb_bundle
    )

    # -----------------------------------------------------
    # CATBOOST FEATURES
    # -----------------------------------------------------

    print(
        "\nGenerating CatBoost predictions..."
    )

    X_cat = X_validation.copy()

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
    ]

    for column in categorical_features:

        if column in X_cat.columns:

            X_cat[column] = (
                X_cat[column]
                .fillna("UNKNOWN")
                .astype(str)
            )

    cat_log_prediction = (
        catboost_model.predict(
            X_cat
        )
    )

    # CatBoost was trained against log1p(target)

    cat_prediction = np.maximum(
        np.expm1(
            cat_log_prediction
        ),
        0,
    )

    # -----------------------------------------------------
    # XGBOOST FEATURES
    # -----------------------------------------------------

    print(
        "\nGenerating XGBoost predictions..."
    )

    X_xgb = (
        xgb_preprocessor.transform(
            X_validation
        )
    )

    print(
        f"Encoded features: "
        f"{X_xgb.shape[1]}"
    )

    xgb_log_prediction = (
        xgb_model.predict(
            X_xgb
        )
    )

    # XGBoost was also trained against log1p(target)

    xgb_prediction = np.maximum(
        np.expm1(
            xgb_log_prediction
        ),
        0,
    )

    # -----------------------------------------------------
    # LOCKED ENSEMBLE
    # -----------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "LOCKED ENSEMBLE"
    )

    print(
        "=" * 70
    )

    print(
        f"CatBoost weight: {CATBOOST_WEIGHT:.2f}"
    )

    print(
        f"XGBoost weight:  {XGB_WEIGHT:.2f}"
    )

    ensemble_prediction = (
        CATBOOST_WEIGHT * cat_prediction
        + XGB_WEIGHT * xgb_prediction
    )

    # -----------------------------------------------------
    # SAFETY CHECKS
    # -----------------------------------------------------

    ensemble_prediction = np.asarray(
        ensemble_prediction,
        dtype=float,
    )

    if len(ensemble_prediction) != expected_rows:

        raise ValueError(
            "Prediction count does not match "
            "validation row count."
        )

    if np.isnan(
        ensemble_prediction
    ).any():

        raise ValueError(
            "Predictions contain NaN values."
        )

    if not np.isfinite(
        ensemble_prediction
    ).all():

        raise ValueError(
            "Predictions contain infinite values."
        )

    if (
        ensemble_prediction <= 0
    ).any():

        raise ValueError(
            "Predictions contain non-positive values."
        )

    # -----------------------------------------------------
    # CREATE REQUIRED SUBMISSION FORMAT
    # -----------------------------------------------------

    submission = pd.DataFrame(
        {
            "load_id": validation_df[
                "load_id"
            ].astype(str),

            "predicted_rate": ensemble_prediction,
        }
    )

    # EXACTLY two columns

    submission = submission[
        [
            "load_id",
            "predicted_rate",
        ]
    ]

    # -----------------------------------------------------
    # FINAL SUBMISSION VALIDATION
    # -----------------------------------------------------

    expected_ids = {
        f"TE-{i:06d}"
        for i in range(
            1,
            expected_rows + 1,
        )
    }

    actual_ids = set(
        submission[
            "load_id"
        ]
    )

    missing_ids = (
        expected_ids
        - actual_ids
    )

    extra_ids = (
        actual_ids
        - expected_ids
    )

    if missing_ids:

        raise ValueError(
            f"Missing {len(missing_ids)} validation IDs."
        )

    if extra_ids:

        raise ValueError(
            f"Found {len(extra_ids)} unexpected validation IDs."
        )

    if (
        submission[
            "load_id"
        ].duplicated().any()
    ):

        raise ValueError(
            "Submission contains duplicate load IDs."
        )

    # -----------------------------------------------------
    # SAVE
    # -----------------------------------------------------

    submission.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # REPORT
    # -----------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "VALIDATION PREDICTIONS CREATED"
    )

    print(
        "=" * 70
    )

    print(
        f"Rows:              {len(submission):,}"
    )

    print(
        f"Columns:           {list(submission.columns)}"
    )

    print(
        f"Unique load IDs:   "
        f"{submission['load_id'].nunique():,}"
    )

    print(
        f"Minimum prediction: "
        f"${submission['predicted_rate'].min():,.2f}"
    )

    print(
        f"Maximum prediction: "
        f"${submission['predicted_rate'].max():,.2f}"
    )

    print(
        f"Mean prediction:    "
        f"${submission['predicted_rate'].mean():,.2f}"
    )

    print(
        f"\nSaved to:"
    )

    print(
        OUTPUT_PATH
    )

    print(
        "\nFirst 10 predictions:"
    )

    print(
        submission.head(10).to_string(
            index=False
        )
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "SUBMISSION FORMAT VALIDATION PASSED"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()