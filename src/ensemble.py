from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

CATBOOST_FILE = (
    MODEL_DIR
    / "catboost_october_validation.csv"
)

XGB_FILE = (
    MODEL_DIR
    / "xgb_log_v2_october_validation.csv"
)

OUTPUT_DIR = (
    MODEL_DIR
    / "ensemble_experiment"
)

OUTPUT_FILE = (
    OUTPUT_DIR
    / "fine_grained_results.csv"
)


def calculate_metrics(actual, predictions):

    mae = mean_absolute_error(
        actual,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predictions,
        )
    )

    r2 = r2_score(
        actual,
        predictions,
    )

    mape = (
        np.mean(
            np.abs(
                (actual - predictions)
                / actual
            )
        )
        * 100
    )

    return mae, rmse, r2, mape


def main():

    print(
        "\nSPOTTER — FINE-GRAINED ENSEMBLE SEARCH\n"
    )

    # --------------------------------------------------
    # Load predictions
    # --------------------------------------------------

    cat = pd.read_csv(
        CATBOOST_FILE
    )

    xgb = pd.read_csv(
        XGB_FILE
    )

    print(
        f"Validation rows: {len(cat):,}"
    )

    # --------------------------------------------------
    # Verify alignment
    # --------------------------------------------------

    if not cat["load_id"].equals(
        xgb["load_id"]
    ):
        raise ValueError(
            "CatBoost and XGBoost load IDs are not aligned."
        )

    if not np.allclose(
        cat["actual_rate"],
        xgb["actual_rate"],
    ):
        raise ValueError(
            "Actual rates do not match."
        )

    actual = cat["actual_rate"].values

    cat_predictions = (
        cat["predicted_rate"].values
    )

    xgb_predictions = (
        xgb["predicted_rate"].values
    )

    # --------------------------------------------------
    # Individual model metrics
    # --------------------------------------------------

    cat_mae, cat_rmse, cat_r2, cat_mape = (
        calculate_metrics(
            actual,
            cat_predictions,
        )
    )

    xgb_mae, xgb_rmse, xgb_r2, xgb_mape = (
        calculate_metrics(
            actual,
            xgb_predictions,
        )
    )

    print("\nINDIVIDUAL MODELS")

    print(
        f"CatBoost   "
        f"MAE=${cat_mae:.2f}  "
        f"RMSE=${cat_rmse:.2f}  "
        f"R²={cat_r2:.4f}  "
        f"MAPE={cat_mape:.2f}%"
    )

    print(
        f"Log-XGB V2 "
        f"MAE=${xgb_mae:.2f}  "
        f"RMSE=${xgb_rmse:.2f}  "
        f"R²={xgb_r2:.4f}  "
        f"MAPE={xgb_mape:.2f}%"
    )

    # --------------------------------------------------
    # Fine-grained search
    #
    # CatBoost: 50% -> 80%
    # XGB:      50% -> 20%
    # Step:      1%
    # --------------------------------------------------

    print(
        "\nFINE-GRAINED WEIGHT SEARCH"
    )

    print(
        "Testing CatBoost weights from "
        "0.50 to 0.80...\n"
    )

    results = []

    for cat_weight in np.arange(
        0.50,
        0.801,
        0.01,
    ):

        cat_weight = round(
            float(cat_weight),
            2,
        )

        xgb_weight = round(
            1.0 - cat_weight,
            2,
        )

        predictions = (
            cat_weight
            * cat_predictions
            +
            xgb_weight
            * xgb_predictions
        )

        mae, rmse, r2, mape = (
            calculate_metrics(
                actual,
                predictions,
            )
        )

        results.append(
            {
                "catboost_weight": cat_weight,
                "xgb_weight": xgb_weight,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "mape": mape,
            }
        )

        print(
            f"CatBoost={cat_weight:.2f} | "
            f"XGB={xgb_weight:.2f} | "
            f"MAE=${mae:.2f} | "
            f"RMSE=${rmse:.2f} | "
            f"MAPE={mape:.2f}%"
        )

    results_df = pd.DataFrame(
        results
    )

    # --------------------------------------------------
    # Find winners
    # --------------------------------------------------

    best_mae = results_df.loc[
        results_df["mae"].idxmin()
    ]

    best_rmse = results_df.loc[
        results_df["rmse"].idxmin()
    ]

    best_mape = results_df.loc[
        results_df["mape"].idxmin()
    ]

    print(
        "\n" + "=" * 60
    )

    print(
        "FINE-GRAINED RESULTS"
    )

    print(
        "=" * 60
    )

    print(
        "\nBEST MAE:"
    )

    print(
        f"CatBoost={best_mae['catboost_weight']:.2f} "
        f"| XGB={best_mae['xgb_weight']:.2f} "
        f"| MAE=${best_mae['mae']:.2f} "
        f"| RMSE=${best_mae['rmse']:.2f} "
        f"| MAPE={best_mae['mape']:.2f}%"
    )

    print(
        "\nBEST RMSE:"
    )

    print(
        f"CatBoost={best_rmse['catboost_weight']:.2f} "
        f"| XGB={best_rmse['xgb_weight']:.2f} "
        f"| RMSE=${best_rmse['rmse']:.2f} "
        f"| MAE=${best_rmse['mae']:.2f} "
        f"| MAPE={best_rmse['mape']:.2f}%"
    )

    print(
        "\nBEST MAPE:"
    )

    print(
        f"CatBoost={best_mape['catboost_weight']:.2f} "
        f"| XGB={best_mape['xgb_weight']:.2f} "
        f"| MAPE={best_mape['mape']:.2f}% "
        f"| MAE=${best_mape['mae']:.2f}"
    )

    # --------------------------------------------------
    # Save experiment
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"\nResults saved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()