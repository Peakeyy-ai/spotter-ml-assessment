from __future__ import annotations

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "train-test (1).csv"

PREDICTIONS_PATH = (
    ROOT
    / "models"
    / "clean_tuned"
    / "ensemble"
    / "october_final_predictions.csv"
)

OUTPUT_DIR = (
    ROOT
    / "models"
    / "clean_tuned"
    / "error_analysis"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_metrics(y_true, predictions):
    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)

    errors = predictions - y_true
    abs_errors = np.abs(errors)

    mae = np.mean(abs_errors)
    rmse = np.sqrt(np.mean(errors ** 2))
    r2 = 1 - (
        np.sum(errors ** 2)
        / np.sum((y_true - np.mean(y_true)) ** 2)
    )

    nonzero = y_true != 0

    mape = (
        np.mean(
            np.abs(
                (y_true[nonzero] - predictions[nonzero])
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


def find_column(df, candidates):
    """
    Find a column using case-insensitive matching.
    """
    lookup = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for candidate in candidates:
        key = candidate.strip().lower()

        if key in lookup:
            return lookup[key]

    return None


def main():

    print("\n" + "=" * 70)
    print("SPOTTER — OCTOBER ENSEMBLE ERROR ANALYSIS")
    print("=" * 70)

    # ---------------------------------------------------------
    # LOAD DATA
    # ---------------------------------------------------------

    print("\nLoading original dataset...")

    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    october = df[
        (df["date"] >= "2025-10-01")
        & (df["date"] <= "2025-10-31")
    ].copy()

    print(f"Dataset rows: {len(df):,}")
    print(f"October rows: {len(october):,}")

    # ---------------------------------------------------------
    # LOAD PREDICTIONS
    # ---------------------------------------------------------

    print("\nLoading ensemble predictions...")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    print(f"Prediction rows: {len(predictions):,}")
    print("Prediction columns:")
    print(list(predictions.columns))

    # ---------------------------------------------------------
    # IDENTIFY PREDICTION COLUMN
    # ---------------------------------------------------------

    prediction_column = find_column(
        predictions,
        [
            "ensemble_prediction",
            "prediction",
            "predicted_rate",
            "predicted_posted_rate",
            "ensemble_pred",
        ],
    )

    if prediction_column is None:

        numeric_columns = predictions.select_dtypes(
            include=np.number
        ).columns.tolist()

        possible = [
            column
            for column in numeric_columns
            if "pred" in column.lower()
        ]

        if len(possible) == 1:
            prediction_column = possible[0]

    if prediction_column is None:

        raise ValueError(
            "\nCould not identify the ensemble prediction column.\n"
            "Open this file and check the prediction columns:\n"
            f"{PREDICTIONS_PATH}\n\n"
            f"Columns found: {list(predictions.columns)}"
        )

    print(
        f"\nUsing prediction column: {prediction_column}"
    )

    # ---------------------------------------------------------
    # IDENTIFY ID COLUMN
    # ---------------------------------------------------------

    id_column_predictions = find_column(
        predictions,
        ["load_id", "id"]
    )

    id_column_data = find_column(
        october,
        ["load_id", "id"]
    )

    # ---------------------------------------------------------
    # ALIGN PREDICTIONS WITH OCTOBER DATA
    # ---------------------------------------------------------

    if (
        id_column_predictions is not None
        and id_column_data is not None
    ):

        print("\nAligning predictions using load_id...")

        merged = october.merge(
            predictions[
                [
                    id_column_predictions,
                    prediction_column,
                ]
            ],
            left_on=id_column_data,
            right_on=id_column_predictions,
            how="inner",
        )

    else:

        print(
            "\nNo load_id available in prediction file."
        )

        print(
            "Aligning predictions by row order..."
        )

        if len(october) != len(predictions):

            raise ValueError(
                "October rows and prediction rows do not match."
            )

        merged = october.copy()

        merged["ensemble_prediction"] = (
            predictions[prediction_column].values
        )

    # ---------------------------------------------------------
    # NORMALIZE PREDICTION COLUMN
    # ---------------------------------------------------------

    if "ensemble_prediction" not in merged.columns:

        merged["ensemble_prediction"] = merged[
            prediction_column
        ]

    # ---------------------------------------------------------
    # TARGET
    # ---------------------------------------------------------

    if "posted_rate" not in merged.columns:

        raise ValueError(
            "posted_rate column was not found."
        )

    merged["actual"] = merged["posted_rate"]

    merged["prediction"] = (
        pd.to_numeric(
            merged["ensemble_prediction"],
            errors="coerce",
        )
    )

    merged = merged.dropna(
        subset=[
            "actual",
            "prediction",
        ]
    )

    # ---------------------------------------------------------
    # ERROR FEATURES
    # ---------------------------------------------------------

    merged["error"] = (
        merged["prediction"]
        - merged["actual"]
    )

    merged["absolute_error"] = (
        merged["error"].abs()
    )

    merged["percentage_error"] = (
        merged["absolute_error"]
        / merged["actual"].replace(0, np.nan)
        * 100
    )

    merged["signed_percentage_error"] = (
        merged["error"]
        / merged["actual"].replace(0, np.nan)
        * 100
    )

    merged["underprediction"] = (
        merged["error"] < 0
    )

    merged["overprediction"] = (
        merged["error"] > 0
    )

    merged["within_5_percent"] = (
        merged["percentage_error"] <= 5
    )

    merged["within_10_percent"] = (
        merged["percentage_error"] <= 10
    )

    merged["within_20_percent"] = (
        merged["percentage_error"] <= 20
    )

    # ---------------------------------------------------------
    # OVERALL METRICS
    # ---------------------------------------------------------

    metrics = calculate_metrics(
        merged["actual"],
        merged["prediction"],
    )

    print("\n" + "=" * 70)
    print("OVERALL OCTOBER PERFORMANCE")
    print("=" * 70)

    print(f"Rows: {len(merged):,}")
    print(f"MAE:  ${metrics['mae']:.2f}")
    print(f"RMSE: ${metrics['rmse']:.2f}")
    print(f"R²:   {metrics['r2']:.4f}")
    print(f"MAPE: {metrics['mape']:.2f}%")

    # ---------------------------------------------------------
    # ACCURACY DISTRIBUTION
    # ---------------------------------------------------------

    within_5 = (
        merged["within_5_percent"].mean() * 100
    )

    within_10 = (
        merged["within_10_percent"].mean() * 100
    )

    within_20 = (
        merged["within_20_percent"].mean() * 100
    )

    print("\n" + "=" * 70)
    print("PREDICTION ACCURACY")
    print("=" * 70)

    print(
        f"Within ±5%:  {within_5:.2f}%"
    )

    print(
        f"Within ±10%: {within_10:.2f}%"
    )

    print(
        f"Within ±20%: {within_20:.2f}%"
    )

    # ---------------------------------------------------------
    # BIAS
    # ---------------------------------------------------------

    mean_error = merged["error"].mean()

    median_error = merged["error"].median()

    overprediction_rate = (
        merged["overprediction"].mean()
        * 100
    )

    underprediction_rate = (
        merged["underprediction"].mean()
        * 100
    )

    print("\n" + "=" * 70)
    print("PREDICTION BIAS")
    print("=" * 70)

    print(
        f"Mean error:   ${mean_error:.2f}"
    )

    print(
        f"Median error: ${median_error:.2f}"
    )

    print(
        f"Overprediction: {overprediction_rate:.2f}%"
    )

    print(
        f"Underprediction: {underprediction_rate:.2f}%"
    )

    # ---------------------------------------------------------
    # WORST ERRORS
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("TOP 20 WORST ABSOLUTE ERRORS")
    print("=" * 70)

    worst = merged.sort_values(
        "absolute_error",
        ascending=False,
    ).head(20)

    display_columns = [
        column
        for column in [
            "load_id",
            "date",
            "pickup",
            "delivery",
            "equipment",
            "distance",
            "weight",
            "quote_signal",
            "market_index",
            "posted_rate",
            "prediction",
            "error",
            "absolute_error",
            "percentage_error",
        ]
        if column in worst.columns
    ]

    print(
        worst[display_columns].to_string(
            index=False
        )
    )

    # ---------------------------------------------------------
    # WORST PERCENTAGE ERRORS
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("TOP 20 WORST PERCENTAGE ERRORS")
    print("=" * 70)

    worst_percentage = merged.sort_values(
        "percentage_error",
        ascending=False,
    ).head(20)

    print(
        worst_percentage[
            display_columns
        ].to_string(index=False)
    )

    # ---------------------------------------------------------
    # ERROR BY EQUIPMENT
    # ---------------------------------------------------------

    if "equipment" in merged.columns:

        print("\n" + "=" * 70)
        print("ERROR BY EQUIPMENT")
        print("=" * 70)

        equipment_results = (
            merged
            .groupby("equipment")
            .apply(
                lambda group: pd.Series(
                    {
                        "rows": len(group),
                        "MAE": np.mean(
                            group["absolute_error"]
                        ),
                        "RMSE": np.sqrt(
                            np.mean(
                                group["error"] ** 2
                            )
                        ),
                        "MAPE": np.mean(
                            group["percentage_error"]
                        ),
                        "mean_error": np.mean(
                            group["error"]
                        ),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
            .sort_values(
                "MAE",
                ascending=False,
            )
        )

        print(
            equipment_results.to_string(
                index=False
            )
        )

        equipment_results.to_csv(
            OUTPUT_DIR
            / "error_by_equipment.csv",
            index=False,
        )

    # ---------------------------------------------------------
    # ERROR BY DISTANCE
    # ---------------------------------------------------------

    if "distance" in merged.columns:

        print("\n" + "=" * 70)
        print("ERROR BY DISTANCE")
        print("=" * 70)

        merged["distance_bucket"] = pd.cut(
            merged["distance"],
            bins=[
                -np.inf,
                100,
                250,
                500,
                1000,
                2000,
                np.inf,
            ],
            labels=[
                "<=100",
                "101-250",
                "251-500",
                "501-1000",
                "1001-2000",
                ">2000",
            ],
        )

        distance_results = (
            merged
            .groupby(
                "distance_bucket",
                observed=True,
            )
            .apply(
                lambda group: pd.Series(
                    {
                        "rows": len(group),
                        "MAE": np.mean(
                            group["absolute_error"]
                        ),
                        "RMSE": np.sqrt(
                            np.mean(
                                group["error"] ** 2
                            )
                        ),
                        "MAPE": np.mean(
                            group["percentage_error"]
                        ),
                        "mean_error": np.mean(
                            group["error"]
                        ),
                    }
                ),
                include_groups=False,
            )
            .reset_index()
        )

        print(
            distance_results.to_string(
                index=False
            )
        )

        distance_results.to_csv(
            OUTPUT_DIR
            / "error_by_distance.csv",
            index=False,
        )

    # ---------------------------------------------------------
    # ERROR BY ACTUAL RATE
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("ERROR BY ACTUAL POSTED RATE")
    print("=" * 70)

    merged["rate_bucket"] = pd.cut(
        merged["actual"],
        bins=[
            -np.inf,
            500,
            750,
            1000,
            1500,
            2000,
            3000,
            5000,
            np.inf,
        ],
        labels=[
            "<=500",
            "501-750",
            "751-1000",
            "1001-1500",
            "1501-2000",
            "2001-3000",
            "3001-5000",
            ">5000",
        ],
    )

    rate_results = (
        merged
        .groupby(
            "rate_bucket",
            observed=True,
        )
        .apply(
            lambda group: pd.Series(
                {
                    "rows": len(group),
                    "MAE": np.mean(
                        group["absolute_error"]
                    ),
                    "RMSE": np.sqrt(
                        np.mean(
                            group["error"] ** 2
                        )
                    ),
                    "MAPE": np.mean(
                        group["percentage_error"]
                    ),
                    "mean_error": np.mean(
                        group["error"]
                    ),
                }
            ),
            include_groups=False,
        )
        .reset_index()
    )

    print(
        rate_results.to_string(
            index=False
        )
    )

    rate_results.to_csv(
        OUTPUT_DIR
        / "error_by_actual_rate.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # SAVE ALL ERROR ANALYSIS
    # ---------------------------------------------------------

    error_output = (
        OUTPUT_DIR
        / "october_error_analysis.csv"
    )

    merged.to_csv(
        error_output,
        index=False,
    )

    # ---------------------------------------------------------
    # SUMMARY JSON
    # ---------------------------------------------------------

    summary = {
        "dataset": "SPOTTER",
        "test_period": "2025-10-01 to 2025-10-31",
        "rows": int(len(merged)),
        "metrics": metrics,
        "accuracy": {
            "within_5_percent": float(within_5),
            "within_10_percent": float(within_10),
            "within_20_percent": float(within_20),
        },
        "bias": {
            "mean_error": float(mean_error),
            "median_error": float(median_error),
            "overprediction_rate": float(
                overprediction_rate
            ),
            "underprediction_rate": float(
                underprediction_rate
            ),
        },
        "ensemble_weights": {
            "catboost": 0.74,
            "xgboost": 0.26,
        },
    }

    summary_path = (
        OUTPUT_DIR
        / "error_analysis_summary.json"
    )

    with open(
        summary_path,
        "w",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    # ---------------------------------------------------------
    # FINAL OUTPUT
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print("FILES SAVED")
    print("=" * 70)

    print(
        f"Full analysis:   {error_output}"
    )

    print(
        f"Summary:         {summary_path}"
    )

    print(
        f"Equipment:       "
        f"{OUTPUT_DIR / 'error_by_equipment.csv'}"
    )

    print(
        f"Distance:        "
        f"{OUTPUT_DIR / 'error_by_distance.csv'}"
    )

    print(
        f"Rate buckets:    "
        f"{OUTPUT_DIR / 'error_by_actual_rate.csv'}"
    )

    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()