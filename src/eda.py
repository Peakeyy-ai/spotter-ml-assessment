from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

TRAIN_FILE = DATA_DIR / "train-test (1).csv"


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
df = pd.read_csv(TRAIN_FILE)

print("=" * 70)
print("SPOTTER FREIGHT RATE DATASET - EDA")
print("=" * 70)

print(f"\nDataset shape: {df.shape}")

print("\nColumns:")
for column in df.columns:
    print(f"  - {column}")


# ---------------------------------------------------------
# Basic information
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(df.dtypes)


# ---------------------------------------------------------
# Missing values
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

missing = df.isna().sum()
missing_pct = (missing / len(df) * 100).round(2)

missing_table = pd.DataFrame(
    {
        "missing_count": missing,
        "missing_percent": missing_pct,
    }
)

print(missing_table[missing_table["missing_count"] > 0])


# ---------------------------------------------------------
# Numerical summary
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("NUMERICAL SUMMARY")
print("=" * 70)

print(df.describe().T)


# ---------------------------------------------------------
# Categorical features
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("CATEGORICAL FEATURES")
print("=" * 70)

for column in ["pickup", "delivery", "equipment"]:
    print(f"\n{column}")
    print(f"Unique values: {df[column].nunique()}")
    print(df[column].value_counts().head(15))


# ---------------------------------------------------------
# Date analysis
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("DATE ANALYSIS")
print("=" * 70)

df["date"] = pd.to_datetime(df["date"])

print(f"Minimum date: {df['date'].min()}")
print(f"Maximum date: {df['date'].max()}")
print(f"Unique dates: {df['date'].nunique()}")


# ---------------------------------------------------------
# Target analysis
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("TARGET: posted_rate")
print("=" * 70)

print(df["posted_rate"].describe())

print(f"\nTarget skewness: {df['posted_rate'].skew():.4f}")

print("\nHighest rates:")
print(
    df[
        [
            "load_id",
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "posted_rate",
        ]
    ]
    .sort_values("posted_rate", ascending=False)
    .head(10)
    .to_string(index=False)
)


# ---------------------------------------------------------
# Correlation with target
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("NUMERICAL CORRELATION WITH posted_rate")
print("=" * 70)

numeric_columns = df.select_dtypes(include="number").columns

correlations = (
    df[numeric_columns]
    .corr()["posted_rate"]
    .sort_values(ascending=False)
)

print(correlations)


# ---------------------------------------------------------
# Average rate by equipment
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("AVERAGE RATE BY EQUIPMENT")
print("=" * 70)

equipment_rates = (
    df.groupby("equipment")["posted_rate"]
    .agg(["count", "mean", "median", "std"])
    .sort_values("mean", ascending=False)
)

print(equipment_rates)


# ---------------------------------------------------------
# Average rate by month
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("AVERAGE RATE BY MONTH")
print("=" * 70)

df["month"] = df["date"].dt.month

monthly_rates = (
    df.groupby("month")["posted_rate"]
    .agg(["count", "mean", "median", "std"])
)

print(monthly_rates)


# ---------------------------------------------------------
# Average rate by distance bucket
# ---------------------------------------------------------
print("\n" + "=" * 70)
print("AVERAGE RATE BY DISTANCE BUCKET")
print("=" * 70)

df["distance_bucket"] = pd.cut(
    df["distance"],
    bins=[0, 250, 500, 750, 1000, 1500, 2000, 3000, float("inf")],
    include_lowest=True,
)

distance_rates = (
    df.groupby("distance_bucket", observed=True)["posted_rate"]
    .agg(["count", "mean", "median"])
)

print(distance_rates)


# ---------------------------------------------------------
# Target distribution plot
# ---------------------------------------------------------
output_dir = ROOT / "eda_outputs"
output_dir.mkdir(exist_ok=True)

plt.figure(figsize=(10, 6))
plt.hist(df["posted_rate"], bins=60)
plt.title("Distribution of Posted Freight Rates")
plt.xlabel("Posted Rate ($)")
plt.ylabel("Number of Loads")
plt.tight_layout()

target_plot = output_dir / "posted_rate_distribution.png"
plt.savefig(target_plot, dpi=150)
plt.close()

print(f"\nSaved target distribution: {target_plot}")


# ---------------------------------------------------------
# Rate over time
# ---------------------------------------------------------
daily_rates = (
    df.groupby("date")["posted_rate"]
    .mean()
    .reset_index()
)

plt.figure(figsize=(12, 6))
plt.plot(daily_rates["date"], daily_rates["posted_rate"])
plt.title("Average Posted Rate Over Time")
plt.xlabel("Date")
plt.ylabel("Average Posted Rate ($)")
plt.xticks(rotation=45)
plt.tight_layout()

time_plot = output_dir / "rate_over_time.png"
plt.savefig(time_plot, dpi=150)
plt.close()

print(f"Saved time-series plot: {time_plot}")


print("\n" + "=" * 70)
print("EDA COMPLETE")
print("=" * 70)