from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# CONFIG
# ============================================================

DATA_PATH = Path("data/train-test (1).csv")
MODEL_DIR = Path("models")

RANDOM_SEED = 42
BATCH_SIZE = 512
EPOCHS = 150
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
PATIENCE = 15

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# FEATURE ENGINEERING
# ============================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Repair invalid weights
    df.loc[df["weight"] <= 0, "weight"] = np.nan

    # Missing numeric values
    df["weight"] = df["weight"].fillna(df["weight"].median())
    df["market_index"] = df["market_index"].fillna(
        df["market_index"].median()
    )

    # Time features
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear

    # Cyclical time features
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    # Distance transformations
    df["distance_squared"] = df["distance"] ** 2
    df["distance_log"] = np.log1p(df["distance"])

    # Weight transformations
    df["weight_log"] = np.log1p(df["weight"])

    # Interaction features
    df["distance_x_quote"] = df["distance"] * df["quote_signal"]
    df["distance_x_market"] = df["distance"] * df["market_index"]
    df["weight_x_distance"] = df["weight"] * df["distance"]

    # Geographic differences
    df["lat_difference"] = (
        df["delivery_lat"] - df["pickup_lat"]
    ).abs()

    df["lon_difference"] = (
        df["delivery_lon"] - df["pickup_lon"]
    ).abs()

    # Approximate geographic distance
    lat1 = np.radians(df["pickup_lat"])
    lon1 = np.radians(df["pickup_lon"])
    lat2 = np.radians(df["delivery_lat"])
    lon2 = np.radians(df["delivery_lon"])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(dlon / 2) ** 2
    )

    df["geo_distance"] = (
        3958.8 * 2 * np.arcsin(np.sqrt(a))
    )

    return df


# ============================================================
# CATEGORICAL ENCODING
# ============================================================

CATEGORICAL_COLUMNS = [
    "pickup",
    "delivery",
    "equipment",
]

NUMERIC_COLUMNS = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "month_sin",
    "month_cos",
    "dow_sin",
    "dow_cos",
    "distance_squared",
    "distance_log",
    "weight_log",
    "distance_x_quote",
    "distance_x_market",
    "weight_x_distance",
    "lat_difference",
    "lon_difference",
    "geo_distance",
]


def build_category_mapping(
    train_df: pd.DataFrame,
):
    mappings = {}

    for column in CATEGORICAL_COLUMNS:
        values = sorted(train_df[column].astype(str).unique())

        # 0 reserved for unknown
        mapping = {
            value: index + 1
            for index, value in enumerate(values)
        }

        mappings[column] = mapping

    return mappings


def encode_categories(
    df: pd.DataFrame,
    mappings,
):
    encoded = []

    for column in CATEGORICAL_COLUMNS:
        mapping = mappings[column]

        values = (
            df[column]
            .astype(str)
            .map(mapping)
            .fillna(0)
            .astype(np.int64)
            .values
        )

        encoded.append(values)

    return np.column_stack(encoded)


# ============================================================
# MODEL
# ============================================================

class TabularMLP(nn.Module):

    def __init__(
        self,
        category_sizes,
        num_numeric_features,
    ):
        super().__init__()

        self.embeddings = nn.ModuleList()

        embedding_dims = []

        for size in category_sizes:
            # Reasonable embedding size for small categories
            dim = min(32, max(4, int(np.ceil(np.sqrt(size)))))
            self.embeddings.append(
                nn.Embedding(size + 1, dim)
            )
            embedding_dims.append(dim)

        embedding_total = sum(embedding_dims)

        input_size = (
            num_numeric_features
            + embedding_total
        )

        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.15),

            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.10),

            nn.Linear(128, 64),
            nn.GELU(),
            nn.Dropout(0.05),

            nn.Linear(64, 1),
        )

    def forward(self, numeric, categorical):

        embedded = []

        for i, embedding in enumerate(
            self.embeddings
        ):
            embedded.append(
                embedding(categorical[:, i])
            )

        x = torch.cat(
            [numeric] + embedded,
            dim=1,
        )

        return self.network(x).squeeze(1)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(
    actual,
    predicted,
):

    mae = mean_absolute_error(
        actual,
        predicted,
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted,
        )
    )

    r2 = r2_score(
        actual,
        predicted,
    )

    mask = actual != 0

    mape = (
        np.mean(
            np.abs(
                (actual[mask] - predicted[mask])
                / actual[mask]
            )
        )
        * 100
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
        "MAPE": float(mape),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("SPOTTER — TABULAR MLP NEURAL NETWORK")
    print("=" * 60)

    print(f"\nDevice: {DEVICE}")

    # --------------------------------------------------------
    # Load
    # --------------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    print(f"\nDataset: {df.shape}")

    df = engineer_features(df)

    # --------------------------------------------------------
    # Temporal split
    # --------------------------------------------------------

    train_mask = (
        df["date"] < "2025-10-01"
    )

    validation_mask = (
        (df["date"] >= "2025-10-01")
        & (df["date"] < "2025-11-01")
    )

    train_df = df.loc[train_mask].copy()
    val_df = df.loc[validation_mask].copy()

    print(
        f"Training rows:   {len(train_df):,}"
    )

    print(
        f"Validation rows: {len(val_df):,}"
    )

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    y_train_actual = train_df["posted_rate"].values
    y_val_actual = val_df["posted_rate"].values

    y_train = np.log1p(
        y_train_actual
    )

    # --------------------------------------------------------
    # Categories
    # --------------------------------------------------------

    mappings = build_category_mapping(
        train_df
    )

    X_train_cat = encode_categories(
        train_df,
        mappings,
    )

    X_val_cat = encode_categories(
        val_df,
        mappings,
    )

    category_sizes = [
        len(mappings[column])
        for column in CATEGORICAL_COLUMNS
    ]

    print(
        "\nCategorical features:"
    )

    for column, size in zip(
        CATEGORICAL_COLUMNS,
        category_sizes,
    ):
        print(
            f"  {column}: {size}"
        )

    # --------------------------------------------------------
    # Numeric features
    # --------------------------------------------------------

    scaler = StandardScaler()

    X_train_num = scaler.fit_transform(
        train_df[NUMERIC_COLUMNS]
    )

    X_val_num = scaler.transform(
        val_df[NUMERIC_COLUMNS]
    )

    # --------------------------------------------------------
    # Tensors
    # --------------------------------------------------------

    train_numeric = torch.tensor(
        X_train_num,
        dtype=torch.float32,
    )

    train_categorical = torch.tensor(
        X_train_cat,
        dtype=torch.long,
    )

    train_target = torch.tensor(
        y_train,
        dtype=torch.float32,
    )

    val_numeric = torch.tensor(
        X_val_num,
        dtype=torch.float32,
    )

    val_categorical = torch.tensor(
        X_val_cat,
        dtype=torch.long,
    )

    val_target = torch.tensor(
        np.log1p(y_val_actual),
        dtype=torch.float32,
    )

    train_dataset = TensorDataset(
        train_numeric,
        train_categorical,
        train_target,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    model = TabularMLP(
        category_sizes=category_sizes,
        num_numeric_features=len(
            NUMERIC_COLUMNS
        ),
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
    )

    criterion = nn.MSELoss()

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print("\nTraining neural network...")

    best_loss = float("inf")
    best_state = None
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):

        model.train()

        train_losses = []

        for (
            numeric,
            categorical,
            target,
        ) in train_loader:

            numeric = numeric.to(DEVICE)
            categorical = categorical.to(DEVICE)
            target = target.to(DEVICE)

            optimizer.zero_grad()

            prediction = model(
                numeric,
                categorical,
            )

            loss = criterion(
                prediction,
                target,
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0,
            )

            optimizer.step()

            train_losses.append(
                loss.item()
            )

        # ----------------------------------------------------
        # Validation
        # ----------------------------------------------------

        model.eval()

        with torch.no_grad():

            val_prediction = model(
                val_numeric.to(DEVICE),
                val_categorical.to(DEVICE),
            )

            val_loss = criterion(
                val_prediction,
                val_target.to(DEVICE),
            ).item()

        scheduler.step(val_loss)

        if epoch == 1 or epoch % 10 == 0:

            print(
                f"Epoch {epoch:3d} | "
                f"train_loss={np.mean(train_losses):.5f} | "
                f"val_loss={val_loss:.5f}"
            )

        # ----------------------------------------------------
        # Early stopping
        # ----------------------------------------------------

        if val_loss < best_loss:

            best_loss = val_loss

            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

            patience_counter = 0

        else:

            patience_counter += 1

            if patience_counter >= PATIENCE:

                print(
                    f"\nEarly stopping at epoch {epoch}"
                )

                break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    model.load_state_dict(
        best_state
    )

    model.eval()

    with torch.no_grad():

        predictions_log = model(
            val_numeric.to(DEVICE),
            val_categorical.to(DEVICE),
        ).cpu().numpy()

    predictions = np.expm1(
        predictions_log
    )

    predictions = np.maximum(
        predictions,
        1e-6,
    )

    # --------------------------------------------------------
    # Metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_val_actual,
        predictions,
    )

    print("\n" + "=" * 50)
    print("NEURAL NETWORK RESULTS")
    print("=" * 50)

    print(
        f"MAE:  ${metrics['MAE']:,.2f}"
    )

    print(
        f"RMSE: ${metrics['RMSE']:,.2f}"
    )

    print(
        f"R²:    {metrics['R2']:.4f}"
    )

    print(
        f"MAPE:  {metrics['MAPE']:.2f}%"
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODEL_DIR
        / "spotter_nn_mlp_model.joblib"
    )

    metrics_path = (
        MODEL_DIR
        / "nn_mlp_metrics.json"
    )

    scaler_path = (
        MODEL_DIR
        / "nn_mlp_scaler.joblib"
    )

    mappings_path = (
        MODEL_DIR
        / "nn_mlp_category_mappings.joblib"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "category_sizes": category_sizes,
            "numeric_columns": NUMERIC_COLUMNS,
            "categorical_columns": CATEGORICAL_COLUMNS,
        },
        model_path,
    )

    joblib.dump(
        scaler,
        scaler_path,
    )

    joblib.dump(
        mappings,
        mappings_path,
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
        )

    print(
        f"\nModel saved: {model_path}"
    )

    print(
        f"Metrics saved: {metrics_path}"
    )

    print(
        "\nExperiment completed successfully."
    )


if __name__ == "__main__":
    main()