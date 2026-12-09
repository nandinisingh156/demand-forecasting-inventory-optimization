"""Corrected daily data pipeline for the Online Retail II project.

Reads every worksheet in data/online_retail_II.xlsx, cleans transactions,
aggregates them by day, fills dates with zero observed demand (not prior-day
copied demand), creates lag/rolling features, and writes
 data/processed_daily_retail.csv.
"""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
INPUT_FILE = DATA_DIR / "online_retail_II.xlsx"
OUTPUT_FILE = DATA_DIR / "processed_daily_retail.csv"


def process_uci_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Raw workbook not found: {INPUT_FILE}\n"
            "Place online_retail_II.xlsx inside the project's data folder."
        )

    print("Reading all worksheets from Online Retail II...")
    sheets = pd.read_excel(INPUT_FILE, sheet_name=None, engine="openpyxl")
    if not sheets:
        raise ValueError("No worksheets were found in the Excel workbook.")

    df = pd.concat(sheets.values(), ignore_index=True)
    required = ["Invoice", "Quantity", "InvoiceDate", "Price", "Customer ID"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Required columns are missing: {missing}")

    print(f"Loaded {len(df):,} transaction rows from {len(sheets)} worksheets.")
    original_rows = len(df)

    # Match the project's cleaning rules.
    df = df.dropna(subset=["Customer ID", "InvoiceDate"]).copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df = df.dropna(subset=["InvoiceDate"])
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)].copy()

    if df.empty:
        raise ValueError("No valid transactions remain after cleaning.")

    df["Date"] = df["InvoiceDate"].dt.normalize()

    daily = (
        df.groupby("Date")
        .agg(
            Total_Demand=("Quantity", "sum"),
            Avg_Price=("Price", "mean"),
            Unique_Customers=("Customer ID", "nunique"),
            Total_Transactions=("Invoice", "nunique"),
        )
        .sort_index()
    )

    # Create a complete daily calendar. Missing days mean no recorded sales:
    # do not copy yesterday's demand into those dates.
    full_dates = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    daily = daily.reindex(full_dates)
    daily.index.name = "Date"
    for col in ["Total_Demand", "Unique_Customers", "Total_Transactions"]:
        daily[col] = daily[col].fillna(0)

    # Average price is undefined on no-transaction dates. Carry the last
    # observed price for a usable model feature; transaction count is zero,
    # so the price-volume interaction is also zero on those dates.
    daily["Avg_Price"] = daily["Avg_Price"].ffill().bfill()

    # Causal historical features: only preceding observations are used.
    daily["Demand_Lag_1"] = daily["Total_Demand"].shift(1)
    daily["Demand_Lag_7"] = daily["Total_Demand"].shift(7)
    daily["Rolling_Mean_7"] = (
        daily["Total_Demand"].shift(1).rolling(window=7, min_periods=7).mean()
    )
    daily["Price_Volume_Interaction"] = (
        daily["Avg_Price"] * daily["Total_Transactions"]
    )
    daily["Is_Weekend"] = daily.index.dayofweek.isin([5, 6]).astype(int)

    daily = daily.dropna().reset_index()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUTPUT_FILE, index=False)

    print("\nData pipeline completed.")
    print(f"Rows before cleaning: {original_rows:,}")
    print(f"Valid transaction rows: {len(df):,}")
    print(f"Daily feature rows saved: {len(daily):,}")
    print(f"Date range: {daily['Date'].min().date()} to {daily['Date'].max().date()}")
    print(f"Output: {OUTPUT_FILE}")
    return daily


if __name__ == "__main__":
    process_uci_data()
