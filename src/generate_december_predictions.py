from __future__ import annotations

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from catboost import Pool


# =========================================================
# PATHS
# =========================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "december-chart-inputs.csv"
TRAIN_PATH = ROOT / "data" / "train-test (1).csv"

CATBOOST_MODEL_PATH = (
    ROOT / "models" / "clean_tuned" / "catboost_best.joblib"
)

XGB_MODEL_PATH = (
    ROOT / "models" / "clean_tuned" / "xgb_best.joblib"
)

OUTPUT_PATH = ROOT / "data" / "december-chart-inputs.csv"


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
    # Imputation
    # -----------------------------------------------------

    df.loc[df["weight"] <= 0, "weight"] = np.nan

    df["weight"] = df["weight"].fillna(
        weight_median
    )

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
            "predicted_rate",
        ],
        errors="ignore",
    )

    return df


# =========================================================
# MODEL EXTRACTION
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
            list(obj.keys()),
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

    print()
    print("=" * 70)
    print("SPOTTER — DECEMBER 2025 PREDICTIONS")
    print("=" * 70)

    # =====================================================
    # LOAD DECEMBER INPUT
    # =====================================================

    print("\nLoading December input data...")

    december = pd.read_csv(
        DATA_PATH
    )

    print(
        f"December rows: {len(december):,}"
    )

    # =====================================================
    # LOAD HISTORICAL DATA
    # =====================================================

    print("\nLoading historical training data...")

    historical = pd.read_csv(
        TRAIN_PATH
    )

    historical["date"] = pd.to_datetime(
        historical["date"]
    )

    # =====================================================
    # TRAINING-ONLY IMPUTATION
    # =====================================================

    weight_series = historical["weight"].copy()

    weight_series = weight_series.mask(
        weight_series <= 0
    )

    weight_median = weight_series.median()

    market_median = historical[
        "market_index"
    ].median()

    quote_median = historical[
        "quote_signal"
    ].median()

    print(
        "\nTraining-only imputation values:"
    )

    print(
        f"Weight median:       {weight_median:.4f}"
    )

    print(
        f"Market index median: {market_median:.4f}"
    )

    print(
        f"Quote signal median: {quote_median:.4f}"
    )

    # =====================================================
    # DECEMBER FIXED INPUTS
    # =====================================================

    december["market_index"] = market_median

    december["quote_signal"] = quote_median

    # =====================================================
    # FIND LEXINGTON -> FORT WAYNE COORDINATES
    # =====================================================

    route_rows = historical[
        (historical["pickup"] == "Lexington")
        & (historical["delivery"] == "Fort Wayne")
    ].copy()

    if len(route_rows) == 0:
        raise ValueError(
            "Could not find Lexington -> Fort Wayne "
            "route in training data."
        )

    pickup_lat = route_rows[
        "pickup_lat"
    ].median()

    pickup_lon = route_rows[
        "pickup_lon"
    ].median()

    delivery_lat = route_rows[
        "delivery_lat"
    ].median()

    delivery_lon = route_rows[
        "delivery_lon"
    ].median()

    december["pickup_lat"] = pickup_lat
    december["pickup_lon"] = pickup_lon
    december["delivery_lat"] = delivery_lat
    december["delivery_lon"] = delivery_lon

    # =====================================================
    # BUILD FEATURES
    # =====================================================

    print(
        "\nBuilding engineered features..."
    )

    X = build_features(
        december,
        weight_median,
        market_median,
    )

    print(
        f"Engineered features: {X.shape[1]}"
    )

    print(
        "Feature columns:"
    )

    print(
        list(X.columns)
    )

    # =====================================================
    # LOAD CATBOOST
    # =====================================================

    print(
        "\nLoading CatBoost..."
    )

    catboost_bundle = joblib.load(
        CATBOOST_MODEL_PATH
    )

    cat_model = extract_catboost_model(
        catboost_bundle
    )

    # =====================================================
    # LOAD XGBOOST
    # =====================================================

    print(
        "\nLoading XGBoost..."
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
    # CATBOOST PREDICTION
    # =====================================================

    print(
        "\nGenerating CatBoost predictions..."
    )

    X_cat = X.copy()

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

    cat_feature_indices = [
        X_cat.columns.get_loc(column)
        for column in categorical_features
        if column in X_cat.columns
    ]

    print(
        "CatBoost categorical feature indices:",
        cat_feature_indices,
    )

    print(
        "CatBoost categorical features:",
        [
            X_cat.columns[index]
            for index in cat_feature_indices
        ],
    )

    # -----------------------------------------------------
    # IMPORTANT:
    # CatBoost requires a Pool when specifying
    # categorical features at prediction time.
    # -----------------------------------------------------

    cat_pool = Pool(
        data=X_cat,
        cat_features=cat_feature_indices,
    )

    cat_log = cat_model.predict(
        cat_pool
    )

    cat_prediction = np.maximum(
        np.expm1(cat_log),
        0,
    )

    # =====================================================
    # XGBOOST PREDICTION
    # =====================================================

    print(
        "\nGenerating XGBoost predictions..."
    )

    X_xgb = (
        xgb_preprocessor.transform(
            X
        )
    )

    print(
        f"Encoded features: {X_xgb.shape[1]}"
    )

    xgb_log = (
        xgb_model.predict(
            X_xgb
        )
    )

    xgb_prediction = np.maximum(
        np.expm1(xgb_log),
        0,
    )

    # =====================================================
    # LOCKED ENSEMBLE
    # =====================================================

    cat_weight = 0.74
    xgb_weight = 0.26

    print()
    print("=" * 70)
    print("LOCKED ENSEMBLE")
    print("=" * 70)

    print(
        f"CatBoost weight: {cat_weight:.2f}"
    )

    print(
        f"XGBoost weight:  {xgb_weight:.2f}"
    )

    final_prediction = (
        cat_weight * cat_prediction
        + xgb_weight * xgb_prediction
    )

    # =====================================================
    # SAVE DECEMBER PREDICTIONS
    # =====================================================

    december["predicted_rate"] = (
        final_prediction
    )

    december = december[
        [
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "date",
            "predicted_rate",
        ]
    ]

    december["date"] = pd.to_datetime(
        december["date"]
    ).dt.strftime(
        "%Y-%m-%d"
    )

    december["predicted_rate"] = (
        december["predicted_rate"]
        .astype(float)
    )

    december.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    # =====================================================
    # SUMMARY
    # =====================================================

    print()
    print("=" * 70)
    print("DECEMBER PREDICTIONS CREATED")
    print("=" * 70)

    print(
        f"Rows:              {len(december):,}"
    )

    print(
        f"Minimum prediction: "
        f"${december['predicted_rate'].min():,.2f}"
    )

    print(
        f"Maximum prediction: "
        f"${december['predicted_rate'].max():,.2f}"
    )

    print(
        f"Mean prediction:    "
        f"${december['predicted_rate'].mean():,.2f}"
    )

    print()
    print("Saved to:")
    print(OUTPUT_PATH)

    print()
    print("First 10 December predictions:")

    print(
        december.head(10).to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print("DECEMBER PREDICTION GENERATION COMPLETE")
    print("=" * 70)


# =========================================================
# ENTRY POINT
# =========================================================

if __name__ == "__main__":
    main()