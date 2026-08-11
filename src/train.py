from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
PLOT_DIR = ROOT / "model_outputs"

MODEL_DIR.mkdir(exist_ok=True)
PLOT_DIR.mkdir(exist_ok=True)

TRAIN_FILE = DATA_DIR / "train-test (1).csv"


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

TARGET = "posted_rate"


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create numerical and categorical features from raw freight data.
    """

    result = df.copy()

    # --------------------------------------------------------
    # Date features
    # --------------------------------------------------------

    result["date"] = pd.to_datetime(result["date"])

    result["year"] = result["date"].dt.year
    result["month"] = result["date"].dt.month
    result["day"] = result["date"].dt.day
    result["day_of_week"] = result["date"].dt.dayofweek
    result["day_of_year"] = result["date"].dt.dayofyear
    result["week_of_year"] = (
        result["date"].dt.isocalendar().week.astype(int)
    )

    result["is_weekend"] = (
        result["day_of_week"] >= 5
    ).astype(int)

    # --------------------------------------------------------
    # Route
    # --------------------------------------------------------

    result["route"] = (
        result["pickup"].astype(str)
        + " -> "
        + result["delivery"].astype(str)
    )

    # --------------------------------------------------------
    # Invalid weights
    # --------------------------------------------------------

    negative_weights = (result["weight"] < 0).sum()

    if negative_weights:
        print(
            f"Replacing {negative_weights:,} negative weights with NaN."
        )

        result.loc[
            result["weight"] < 0,
            "weight"
        ] = np.nan

    # --------------------------------------------------------
    # Missing numerical values
    # --------------------------------------------------------

    result["weight"] = result["weight"].fillna(
        result["weight"].median()
    )

    result["market_index"] = result["market_index"].fillna(
        result["market_index"].median()
    )

    # --------------------------------------------------------
    # Geographic features
    # --------------------------------------------------------

    result["lat_difference"] = (
        result["delivery_lat"]
        - result["pickup_lat"]
    ).abs()

    result["lon_difference"] = (
        result["delivery_lon"]
        - result["pickup_lon"]
    ).abs()

    # Haversine distance
    lat1 = np.radians(result["pickup_lat"])
    lon1 = np.radians(result["pickup_lon"])

    lat2 = np.radians(result["delivery_lat"])
    lon2 = np.radians(result["delivery_lon"])

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2) ** 2
    )

    a = np.clip(a, 0, 1)

    result["geo_distance"] = (
        3958.8
        * 2
        * np.arcsin(np.sqrt(a))
    )

    # --------------------------------------------------------
    # Distance features
    # --------------------------------------------------------

    result["distance_log"] = np.log1p(
        result["distance"]
    )

    result["distance_squared"] = (
        result["distance"] ** 2
    )

    # --------------------------------------------------------
    # Weight features
    # --------------------------------------------------------

    result["weight_log"] = np.log1p(
        result["weight"].clip(lower=0)
    )

    result["weight_per_mile"] = (
        result["weight"]
        / result["distance"].replace(0, np.nan)
    )

    result["weight_per_mile"] = (
        result["weight_per_mile"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    return result


# ============================================================
# CATEGORICAL ENCODING
# ============================================================

def prepare_data(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
):
    """
    Encode categorical features using pandas.

    The mapping is created using training data only.
    """

    categorical_columns = [
        "pickup",
        "delivery",
        "equipment",
        "route",
    ]

    train = train_df.copy()
    valid = valid_df.copy()

    for column in categorical_columns:

        categories = sorted(
            train[column]
            .astype(str)
            .unique()
        )

        mapping = {
            value: index
            for index, value in enumerate(categories)
        }

        train[column] = (
            train[column]
            .astype(str)
            .map(mapping)
            .fillna(-1)
            .astype(int)
        )

        valid[column] = (
            valid[column]
            .astype(str)
            .map(mapping)
            .fillna(-1)
            .astype(int)
        )

    # Remove fields that should not directly enter the model.
    drop_columns = [
        "load_id",
        "date",
        TARGET,
    ]

    train = train.drop(
        columns=drop_columns,
        errors="ignore",
    )

    valid = valid.drop(
        columns=drop_columns,
        errors="ignore",
    )

    # Ensure identical column ordering.
    valid = valid[train.columns]

    # Replace remaining missing/infinite values.
    train = train.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid = valid.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    medians = train.median(numeric_only=True)

    train = train.fillna(medians)
    valid = valid.fillna(medians)

    return train, valid


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> dict:

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    ss_res = np.sum(errors ** 2)

    ss_tot = np.sum(
        (actual - np.mean(actual)) ** 2
    )

    r2 = 1 - (ss_res / ss_tot)

    mape = np.mean(
        np.abs(errors)
        / np.maximum(np.abs(actual), 1e-8)
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 80)
print("SPOTTER FREIGHT RATE MODEL")
print("=" * 80)

print("\nLoading data...")

df = pd.read_csv(TRAIN_FILE)

print(f"Dataset shape: {df.shape}")

df = create_features(df)

df = df.sort_values(
    "date"
).reset_index(drop=True)


# ============================================================
# TIME-BASED SPLIT
# ============================================================

train_mask = (
    df["date"]
    < pd.Timestamp("2025-10-01")
)

valid_mask = (
    df["date"]
    >= pd.Timestamp("2025-10-01")
)

train_df = df.loc[
    train_mask
].copy()

valid_df = df.loc[
    valid_mask
].copy()


print("\n" + "=" * 80)
print("TIME-BASED VALIDATION")
print("=" * 80)

print(
    "Training:",
    train_df["date"].min().date(),
    "→",
    train_df["date"].max().date(),
)

print(
    "Validation:",
    valid_df["date"].min().date(),
    "→",
    valid_df["date"].max().date(),
)

print(
    f"Training rows:   {len(train_df):,}"
)

print(
    f"Validation rows: {len(valid_df):,}"
)


# ============================================================
# PREPARE FEATURES
# ============================================================

X_train, X_valid = prepare_data(
    train_df,
    valid_df,
)

y_train = train_df[TARGET].astype(float)
y_valid = valid_df[TARGET].astype(float)


print("\nNumber of model features:", X_train.shape[1])


# ============================================================
# XGBOOST MODEL
# ============================================================

print("\n" + "=" * 80)
print("TRAINING XGBOOST")
print("=" * 80)

model = xgb.XGBRegressor(
    objective="reg:squarederror",

    n_estimators=1000,

    learning_rate=0.035,

    max_depth=8,

    min_child_weight=5,

    subsample=0.85,

    colsample_bytree=0.85,

    reg_alpha=0.05,

    reg_lambda=1.0,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    tree_method="hist",
)


model.fit(
    X_train,
    y_train,
    eval_set=[
        (X_valid, y_valid)
    ],
    verbose=100,
)


# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating validation predictions...")

predictions = model.predict(
    X_valid
)

predictions = np.maximum(
    predictions,
    0.01,
)


# ============================================================
# METRICS
# ============================================================

metrics = calculate_metrics(
    y_valid.to_numpy(),
    predictions,
)


print("\n" + "=" * 80)
print("VALIDATION RESULTS")
print("=" * 80)

print(
    f"MAE:  ${metrics['mae']:,.2f}"
)

print(
    f"RMSE: ${metrics['rmse']:,.2f}"
)

print(
    f"R²:    {metrics['r2']:.4f}"
)

print(
    f"MAPE:  {metrics['mape']:.2f}%"
)


# ============================================================
# VALIDATION OUTPUT
# ============================================================

validation_output = pd.DataFrame(
    {
        "load_id": valid_df["load_id"].values,
        "actual_rate": y_valid.values,
        "predicted_rate": predictions,
    }
)

validation_output["absolute_error"] = (
    validation_output["actual_rate"]
    - validation_output["predicted_rate"]
).abs()

validation_output.to_csv(
    MODEL_DIR
    / "october_validation_predictions.csv",
    index=False,
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame(
    {
        "feature": X_train.columns,
        "importance": model.feature_importances_,
    }
).sort_values(
    "importance",
    ascending=False,
)

feature_importance.to_csv(
    MODEL_DIR
    / "feature_importance.csv",
    index=False,
)


# ============================================================
# GRAPH 1 — ACTUAL VS PREDICTED
# ============================================================

plt.figure(
    figsize=(9, 7),
    dpi=160,
)

sample_size = min(
    5000,
    len(validation_output),
)

plot_sample = validation_output.sample(
    sample_size,
    random_state=RANDOM_STATE,
)

plt.scatter(
    plot_sample["actual_rate"],
    plot_sample["predicted_rate"],
    alpha=0.25,
    s=12,
)

maximum = max(
    plot_sample["actual_rate"].max(),
    plot_sample["predicted_rate"].max(),
)

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--",
    linewidth=2,
)

plt.xlabel("Actual posted rate ($)")
plt.ylabel("Predicted rate ($)")

plt.title(
    "Actual vs Predicted Freight Rates",
    fontsize=15,
    fontweight="bold",
)

plt.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "actual_vs_predicted.png",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# GRAPH 2 — RESIDUAL DISTRIBUTION
# ============================================================

residuals = (
    validation_output["actual_rate"]
    - validation_output["predicted_rate"]
)

plt.figure(
    figsize=(10, 6),
    dpi=160,
)

plt.hist(
    residuals,
    bins=60,
    alpha=0.8,
)

plt.axvline(
    0,
    linestyle="--",
    linewidth=2,
)

plt.xlabel("Prediction error ($)")
plt.ylabel("Number of loads")

plt.title(
    "Validation Prediction Errors",
    fontsize=15,
    fontweight="bold",
)

plt.grid(
    axis="y",
    alpha=0.2,
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "residual_distribution.png",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# GRAPH 3 — FEATURE IMPORTANCE
# ============================================================

top_features = (
    feature_importance
    .head(15)
    .sort_values(
        "importance",
        ascending=True,
    )
)

plt.figure(
    figsize=(10, 7),
    dpi=160,
)

plt.barh(
    top_features["feature"],
    top_features["importance"],
)

plt.xlabel("Importance")

plt.title(
    "Top 15 XGBoost Features",
    fontsize=15,
    fontweight="bold",
)

plt.grid(
    axis="x",
    alpha=0.2,
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "feature_importance.png",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# GRAPH 4 — ACTUAL/PREDICTED OVER TIME
# ============================================================

daily = (
    valid_df[
        ["date"]
    ]
    .copy()
)

daily["actual"] = (
    validation_output["actual_rate"].values
)

daily["predicted"] = (
    validation_output["predicted_rate"].values
)

daily = (
    daily
    .groupby("date")
    [["actual", "predicted"]]
    .mean()
    .reset_index()
)

plt.figure(
    figsize=(12, 6),
    dpi=160,
)

plt.plot(
    daily["date"],
    daily["actual"],
    linewidth=2,
    label="Actual",
)

plt.plot(
    daily["date"],
    daily["predicted"],
    linewidth=2,
    label="Predicted",
)

plt.xlabel("Date")
plt.ylabel("Average rate ($)")

plt.title(
    "October Actual vs Predicted Daily Rates",
    fontsize=15,
    fontweight="bold",
)

plt.legend()

plt.grid(
    axis="y",
    alpha=0.2,
)

plt.xticks(
    rotation=35
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "daily_actual_vs_predicted.png",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# SAVE MODEL
# ============================================================

model_path = (
    MODEL_DIR
    / "spotter_xgboost_model.joblib"
)

joblib.dump(
    model,
    model_path,
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_output = {
    **metrics,
    "training_rows": int(len(train_df)),
    "validation_rows": int(len(valid_df)),
    "training_start": str(
        train_df["date"].min().date()
    ),
    "training_end": str(
        train_df["date"].max().date()
    ),
    "validation_start": str(
        valid_df["date"].min().date()
    ),
    "validation_end": str(
        valid_df["date"].max().date()
    ),
    "feature_count": int(
        X_train.shape[1]
    ),
}

with open(
    MODEL_DIR / "validation_metrics.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        metrics_output,
        file,
        indent=2,
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("FILES CREATED")
print("=" * 80)

print(
    f"Model: {model_path}"
)

print(
    f"Validation predictions: "
    f"{MODEL_DIR / 'october_validation_predictions.csv'}"
)

print(
    f"Metrics: "
    f"{MODEL_DIR / 'validation_metrics.json'}"
)

print(
    f"Feature importance: "
    f"{MODEL_DIR / 'feature_importance.csv'}"
)

print(
    f"Graphs: {PLOT_DIR}"
)

print("\nTraining pipeline completed successfully.")