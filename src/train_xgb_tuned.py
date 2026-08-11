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

RANDOM_STATE = 42
TARGET = "posted_rate"


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def create_features(df: pd.DataFrame) -> pd.DataFrame:

    result = df.copy()

    result["date"] = pd.to_datetime(result["date"])

    # Time features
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

    # Cyclic time features
    result["month_sin"] = np.sin(
        2 * np.pi * result["month"] / 12
    )

    result["month_cos"] = np.cos(
        2 * np.pi * result["month"] / 12
    )

    result["dow_sin"] = np.sin(
        2 * np.pi * result["day_of_week"] / 7
    )

    result["dow_cos"] = np.cos(
        2 * np.pi * result["day_of_week"] / 7
    )

    # Route
    result["route"] = (
        result["pickup"].astype(str)
        + " -> "
        + result["delivery"].astype(str)
    )

    # Clean impossible weights
    result.loc[
        result["weight"] < 0,
        "weight"
    ] = np.nan

    # Missing values
    result["weight"] = result["weight"].fillna(
        result["weight"].median()
    )

    result["market_index"] = result["market_index"].fillna(
        result["market_index"].median()
    )

    # Geographic differences
    result["lat_difference"] = (
        result["delivery_lat"]
        - result["pickup_lat"]
    ).abs()

    result["lon_difference"] = (
        result["delivery_lon"]
        - result["pickup_lon"]
    ).abs()

    # Haversine geographic distance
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

    # Distance transformations
    result["distance_log"] = np.log1p(
        result["distance"]
    )

    result["distance_squared"] = (
        result["distance"] ** 2
    )

    # Weight transformations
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

    # Useful interactions
    result["market_x_quote"] = (
        result["market_index"]
        * result["quote_signal"]
    )

    result["distance_x_market"] = (
        result["distance"]
        * result["market_index"]
    )

    result["distance_x_quote"] = (
        result["distance"]
        * result["quote_signal"]
    )

    return result


# ============================================================
# ENCODING
# ============================================================

def prepare_data(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
):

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

    valid = valid[train.columns]

    train = train.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    valid = valid.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    medians = train.median(
        numeric_only=True
    )

    train = train.fillna(medians)
    valid = valid.fillna(medians)

    return train, valid


# ============================================================
# METRICS
# ============================================================

def metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    error = actual - predicted

    mae = np.mean(
        np.abs(error)
    )

    rmse = np.sqrt(
        np.mean(error ** 2)
    )

    ss_res = np.sum(
        error ** 2
    )

    ss_tot = np.sum(
        (actual - actual.mean()) ** 2
    )

    r2 = 1 - ss_res / ss_tot

    mape = np.mean(
        np.abs(error)
        / np.maximum(
            np.abs(actual),
            1e-8,
        )
    ) * 100

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": float(mape),
    }


# ============================================================
# LOAD
# ============================================================

print("=" * 80)
print("SPOTTER — TUNED XGBOOST EXPERIMENT")
print("=" * 80)

df = pd.read_csv(
    TRAIN_FILE
)

print(
    f"\nDataset: {df.shape}"
)

df = create_features(df)

df = df.sort_values(
    "date"
).reset_index(drop=True)


# ============================================================
# TIME SPLIT
# ============================================================

train_df = df[
    df["date"]
    < pd.Timestamp("2025-10-01")
].copy()

valid_df = df[
    df["date"]
    >= pd.Timestamp("2025-10-01")
].copy()

print(
    f"Training rows:   {len(train_df):,}"
)

print(
    f"Validation rows: {len(valid_df):,}"
)


# ============================================================
# FEATURES
# ============================================================

X_train, X_valid = prepare_data(
    train_df,
    valid_df,
)

y_train = train_df[TARGET]
y_valid = valid_df[TARGET]


print(
    f"Features: {X_train.shape[1]}"
)


# ============================================================
# TUNED MODEL
# ============================================================

model = xgb.XGBRegressor(

    objective="reg:squarederror",

    n_estimators=2000,

    learning_rate=0.025,

    max_depth=6,

    min_child_weight=8,

    subsample=0.85,

    colsample_bytree=0.85,

    reg_alpha=0.10,

    reg_lambda=2.0,

    gamma=0.0,

    max_bin=256,

    random_state=RANDOM_STATE,

    n_jobs=-1,

    tree_method="hist",

    # XGBoost 3.x:
    # early stopping belongs here,
    # NOT inside .fit()
    early_stopping_rounds=75,
)


# ============================================================
# TRAIN
# ============================================================

print("\nTraining tuned XGBoost...")

model.fit(
    X_train,
    y_train,

    eval_set=[
        (X_valid, y_valid)
    ],

    verbose=100,
)


# ============================================================
# PREDICTION
# ============================================================

predicted = model.predict(
    X_valid
)

predicted = np.maximum(
    predicted,
    0.01,
)


# ============================================================
# RESULTS
# ============================================================

results = metrics(
    y_valid,
    predicted,
)

print("\n" + "=" * 80)
print("TUNED XGBOOST RESULTS")
print("=" * 80)

print(
    f"MAE:  ${results['mae']:,.2f}"
)

print(
    f"RMSE: ${results['rmse']:,.2f}"
)

print(
    f"R²:    {results['r2']:.4f}"
)

print(
    f"MAPE:  {results['mape']:.2f}%"
)

print(
    f"Best iteration: {model.best_iteration}"
)


# ============================================================
# SAVE RESULTS
# ============================================================

output = pd.DataFrame({

    "load_id":
        valid_df["load_id"].values,

    "actual_rate":
        y_valid.values,

    "predicted_rate":
        predicted,

})

output["absolute_error"] = (
    output["actual_rate"]
    - output["predicted_rate"]
).abs()

output.to_csv(
    MODEL_DIR
    / "xgb_tuned_october_validation.csv",
    index=False,
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = pd.DataFrame({

    "feature":
        X_train.columns,

    "importance":
        model.feature_importances_,

}).sort_values(
    "importance",
    ascending=False,
)

importance.to_csv(
    MODEL_DIR
    / "xgb_tuned_feature_importance.csv",
    index=False,
)


# ============================================================
# GRAPH — ACTUAL VS PREDICTED
# ============================================================

sample = output.sample(
    min(5000, len(output)),
    random_state=RANDOM_STATE,
)

plt.figure(
    figsize=(9, 7),
    dpi=160,
)

plt.scatter(
    sample["actual_rate"],
    sample["predicted_rate"],
    alpha=0.25,
    s=12,
)

maximum = max(
    sample["actual_rate"].max(),
    sample["predicted_rate"].max(),
)

plt.plot(
    [0, maximum],
    [0, maximum],
    linestyle="--",
    linewidth=2,
)

plt.xlabel(
    "Actual posted rate ($)"
)

plt.ylabel(
    "Predicted rate ($)"
)

plt.title(
    "Tuned XGBoost — Actual vs Predicted",
    fontsize=15,
    fontweight="bold",
)

plt.grid(
    alpha=0.2
)

plt.tight_layout()

plt.savefig(
    PLOT_DIR
    / "xgb_tuned_actual_vs_predicted.png",
    bbox_inches="tight",
)

plt.close()


# ============================================================
# SAVE MODEL
# ============================================================

joblib.dump(
    model,
    MODEL_DIR
    / "spotter_xgboost_tuned.joblib",
)


# ============================================================
# SAVE METRICS
# ============================================================

with open(
    MODEL_DIR
    / "xgb_tuned_metrics.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        {
            **results,
            "best_iteration":
                int(model.best_iteration),
            "feature_count":
                int(X_train.shape[1]),
        },
        f,
        indent=2,
    )


print("\nExperiment completed successfully.")