from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train-test (1).csv"
MODEL_PATH = ROOT / "models" / "spotter_catboost_log_model.joblib"
OUTPUT_PATH = ROOT / "models" / "catboost_october_validation.csv"


def build_features(df):
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Clean invalid weights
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

    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Distance features
    df["distance_squared"] = df["distance"] ** 2
    df["distance_log"] = np.log1p(df["distance"])

    # Geographic features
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

    # Remove columns not used by model
    df = df.drop(
        columns=[
            "load_id",
            "date",
            "posted_rate",
        ],
        errors="ignore",
    )

    return df


def main():

    print("\nSPOTTER — CATBOOST OCTOBER PREDICTIONS\n")

    # Load data
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    # October validation set
    val_df = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print(f"Validation rows: {len(val_df):,}")

    # Keep identifiers and target
    load_ids = val_df["load_id"].copy()
    actual_rates = val_df["posted_rate"].copy()

    # Build features
    X_val = build_features(val_df)

    categorical_features = [
        "pickup",
        "delivery",
        "equipment",
    ]

    categorical_indices = [
        X_val.columns.get_loc(column)
        for column in categorical_features
    ]

    # Clean categorical columns
    for column in categorical_features:
        X_val[column] = (
            X_val[column]
            .fillna("UNKNOWN")
            .astype(str)
        )

    # Load existing CatBoost model
    print("Loading CatBoost model...")

    model = joblib.load(MODEL_PATH)

    # Predict log target
    predictions_log = model.predict(
        X_val
    )

    # Convert back to dollars
    predictions = np.expm1(
        predictions_log
    )

    predictions = np.maximum(
        predictions,
        0
    )

    # Build output
    output = pd.DataFrame({
        "load_id": load_ids,
        "actual_rate": actual_rates,
        "predicted_rate": predictions,
    })

    output["absolute_error"] = (
        np.abs(
            output["actual_rate"]
            - output["predicted_rate"]
        )
    )

    # Save
    output.to_csv(
        OUTPUT_PATH,
        index=False
    )

    # Metrics
    mae = output["absolute_error"].mean()

    rmse = np.sqrt(
        np.mean(
            (
                output["actual_rate"]
                - output["predicted_rate"]
            ) ** 2
        )
    )

    mape = (
        np.mean(
            np.abs(
                (
                    output["actual_rate"]
                    - output["predicted_rate"]
                )
                / output["actual_rate"]
            )
        )
        * 100
    )

    print("\nCATBOOST OCTOBER PREDICTIONS")
    print("=" * 45)
    print(f"MAE:  ${mae:.2f}")
    print(f"RMSE: ${rmse:.2f}")
    print(f"MAPE: {mape:.2f}%")

    print(f"\nSaved: {OUTPUT_PATH}")

    print("\nFirst 5 predictions:")
    print(
        output.head().to_string(index=False)
    )


if __name__ == "__main__":
    main()