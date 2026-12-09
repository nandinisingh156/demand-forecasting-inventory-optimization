"""Create report-ready figures for the Enterprise Supply Chain project.

Expected project layout:
  project_folder/
    data/online_retail_II.xlsx
    data/processed_daily_retail.csv
    make_report_figures.py

Run from the project folder:
  python make_report_figures.py

All figure files are saved as 300-DPI PNGs in report_figures/.
"""
from pathlib import Path
import warnings

try:
    import cbcbox
except ImportError as exc:
    raise SystemExit(
        "CBC helper is missing. Install it with: python -m pip install cbcbox"
    ) from exc
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import pulp
except ImportError as exc:
    raise SystemExit(
        "PuLP is not installed. Run: pip install 'pulp>=2.7,<4'"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "report_figures"
RAW_FILE = DATA_DIR / "online_retail_II.xlsx"
PROCESSED_FILE = DATA_DIR / "processed_daily_retail.csv"
FIG_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Demand_Lag_1",
    "Demand_Lag_7",
    "Rolling_Mean_7",
    "Avg_Price",
    "Price_Volume_Interaction",
    "Is_Weekend",
]
TARGET = "Total_Demand"


def save_figure(filename: str) -> None:
    path = FIG_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def add_box(ax, xy, width, height, text, fontsize=10):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        linewidth=1.2, edgecolor="#334155", facecolor="#eaf2f8"
    )
    ax.add_patch(patch)
    ax.text(x + width / 2, y + height / 2, text,
            ha="center", va="center", fontsize=fontsize, wrap=True)


def add_arrow(ax, start, end):
    ax.annotate(
        "", xy=end, xytext=start,
        arrowprops={"arrowstyle": "->", "lw": 1.5, "color": "#475569"}
    )


def load_processed() -> pd.DataFrame:
    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"{PROCESSED_FILE} not found. First run data_pipeline_corrected.py."
        )
    df = pd.read_csv(PROCESSED_FILE, parse_dates=["Date"])
    required = ["Date", TARGET, *FEATURES]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            f"Processed file is missing columns: {missing}. "
            "Run data_pipeline_corrected.py to rebuild it."
        )
    df = df.sort_values("Date").set_index("Date")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET, *FEATURES])
    if len(df) < 20:
        raise ValueError("Not enough processed daily rows for the requested figures.")
    return df


def make_dataset_sample():
    if not RAW_FILE.exists():
        warnings.warn("Raw Excel workbook not found; skipping Figure 3.1.")
        return
    sample = pd.read_excel(RAW_FILE, sheet_name=0, nrows=8, engine="openpyxl")
    fig, ax = plt.subplots(figsize=(14, 3.8))
    ax.axis("off")
    ax.set_title("Sample Records from UCI Online Retail II", fontsize=14, pad=15)
    table = ax.table(
        cellText=sample.fillna("").astype(str).values,
        colLabels=sample.columns.tolist(),
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    table.scale(1, 1.45)
    save_figure("figure_3_1_dataset_sample.png")


def make_dataset_figures(df):
    # Figure 3.2: monthly demand. This is reliable only after using the
    # corrected pipeline, which sets missing transaction dates to zero demand.
    monthly = df[TARGET].resample("MS").sum()
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(monthly.index, monthly.values, marker="o", linewidth=1.8)
    ax.set_title("Monthly Retail Demand Trend")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total demand (units)")
    ax.grid(True, alpha=0.25)
    save_figure("figure_3_2_monthly_demand.png")

    # Figure 3.3: weekday average demand.
    weekday = df.groupby(df.index.dayofweek)[TARGET].mean()
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    weekday = weekday.reindex(range(7))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, weekday.values)
    ax.set_title("Average Daily Demand by Weekday")
    ax.set_xlabel("Day of week")
    ax.set_ylabel("Average demand (units)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    save_figure("figure_3_3_weekday_demand.png")

    # Figure 3.4: distribution of daily demand.
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df[TARGET].dropna(), bins=35, edgecolor="black", alpha=0.8)
    ax.set_title("Distribution of Daily Retail Demand")
    ax.set_xlabel("Daily demand (units)")
    ax.set_ylabel("Number of days")
    ax.grid(axis="y", alpha=0.2)
    save_figure("figure_3_4_demand_distribution.png")


def make_architecture_figures():
    # Figure 4.1: project system architecture.
    fig, ax = plt.subplots(figsize=(10, 11))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 12)
    ax.axis("off")
    boxes = [
        ("UCI Online Retail II\nExcel transaction workbook", 10.6),
        ("Data cleaning and preprocessing\nPandas / NumPy", 9.0),
        ("Daily aggregation and feature engineering\nLags, rolling mean, price-volume, weekend", 7.4),
        ("Processed daily dataset\nprocessed_daily_retail.csv", 5.8),
        ("Demand forecasting\nRandom Forest Regression", 4.2),
        ("Inventory optimization\nPuLP / CBC integer model", 2.6),
        ("Interactive dashboard\nStreamlit / Plotly", 1.0),
    ]
    x, w, h = 1.0, 8.0, 0.9
    for text, y in boxes:
        add_box(ax, (x, y), w, h, text, fontsize=10)
    for i in range(len(boxes) - 1):
        y1 = boxes[i][1]
        y2 = boxes[i + 1][1] + h
        add_arrow(ax, (5, y1), (5, y2))
    ax.set_title("Enterprise Supply Chain Forecasting and Optimization Architecture", fontsize=13, pad=15)
    save_figure("figure_4_1_system_architecture.png")

    # Figure 4.2: feature engineering overview.
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    add_box(ax, (0.3, 2.8), 2.3, 1.1, "Daily transaction data\nTotal_Demand, Avg_Price,\nTotal_Transactions, Date", 9)
    add_box(ax, (3.5, 4.8), 2.3, 1.0, "Historical demand\nLag 1, Lag 7", 9)
    add_box(ax, (3.5, 3.0), 2.3, 1.0, "Rolling statistic\nRolling Mean 7", 9)
    add_box(ax, (3.5, 1.2), 2.3, 1.0, "Temporal / interaction\nWeekend, Price × Transactions", 9)
    add_box(ax, (7.4, 2.8), 3.8, 1.2, "Random Forest input features\nSix selected predictors", 10)
    add_arrow(ax, (2.6, 3.35), (3.5, 5.25))
    add_arrow(ax, (2.6, 3.35), (3.5, 3.5))
    add_arrow(ax, (2.6, 3.35), (3.5, 1.7))
    add_arrow(ax, (5.8, 5.25), (7.4, 3.65))
    add_arrow(ax, (5.8, 3.5), (7.4, 3.4))
    add_arrow(ax, (5.8, 1.7), (7.4, 3.1))
    ax.set_title("Feature Engineering Overview", fontsize=14, pad=12)
    save_figure("figure_4_2_feature_engineering.png")


def train_and_export_forecasts(df):
    split = int(len(df) * 0.85)
    train, test = df.iloc[:split], df.iloc[split:]
    if len(train) < 5 or len(test) < 7:
        raise ValueError("Need at least 7 test rows and sufficient training rows.")

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])

    results = pd.DataFrame({
        "Date": test.index,
        "Actual_Demand": test[TARGET].to_numpy(),
        "Predicted_Demand": predictions,
    })
    results["Error"] = results["Actual_Demand"] - results["Predicted_Demand"]
    results["Absolute_Error"] = results["Error"].abs()
    results.to_csv(DATA_DIR / "test_forecast_results.csv", index=False)

    # Metrics; MAPE excludes zero actual values because division by zero is undefined.
    y_true = results["Actual_Demand"].to_numpy()
    y_pred = results["Predicted_Demand"].to_numpy()
    nonzero = y_true != 0
    mape = (np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100
            if nonzero.any() else np.nan)
    metrics = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mean_squared_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAPE_percent_excluding_zero_actuals": mape,
        "R2": r2_score(y_true, y_pred),
    }
    pd.DataFrame([metrics]).to_csv(DATA_DIR / "forecast_metrics.csv", index=False)

    # Figure 5.1: entire chronological test period, not only 7 observations.
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(results["Date"], results["Actual_Demand"], label="Actual demand", linewidth=1.5)
    ax.plot(results["Date"], results["Predicted_Demand"], label="Predicted demand", linewidth=1.5)
    ax.set_title("Actual vs Predicted Demand (Chronological Test Set)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Demand (units)")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.autofmt_xdate()
    save_figure("figure_5_1_actual_vs_predicted.png")

    # Figure 5.2: Random Forest feature importance.
    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_,
    }).sort_values("Importance", ascending=True)
    importance.to_csv(DATA_DIR / "feature_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(importance["Feature"], importance["Importance"])
    ax.set_title("Random Forest Feature Importance")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Input feature")
    ax.grid(axis="x", alpha=0.25)
    save_figure("figure_5_2_feature_importance.png")

    # Figure 8.1: test residual/error distribution.
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(results["Error"], bins=30, edgecolor="black", alpha=0.8)
    ax.axvline(0, linestyle="--", linewidth=1.5, label="Zero error")
    ax.set_title("Distribution of Forecast Errors")
    ax.set_xlabel("Actual demand - predicted demand")
    ax.set_ylabel("Number of test observations")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_figure("figure_8_1_forecast_error_distribution.png")

    print("\nForecast evaluation metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}" if pd.notna(value) else f"  {key}: not available")
    print(f"Saved forecast outputs in: {DATA_DIR}")
    return model, results, metrics


def solve_inventory(
    forecast_values,
    initial_stock=15000,
    holding_cost=1.0,
    shortage_cost=20.0,
    max_capacity=50000,
):
    """Solve the project's integer inventory optimization model.

    Forecast values are rounded to non-negative whole units because the
    order, inventory, and shortage decision variables are integers.
    The objective matches the current project formulation: holding cost
    plus shortage penalty. A purchasing/ordering cost is not included.
    """
    raw_demand = np.asarray(forecast_values, dtype=float)
    if raw_demand.ndim != 1 or raw_demand.size == 0:
        raise ValueError("forecast_values must be a non-empty one-dimensional sequence.")
    if not np.isfinite(raw_demand).all():
        raise ValueError("forecast_values contains NaN or infinite values.")
    if initial_stock < 0:
        raise ValueError("initial_stock must be non-negative.")
    if holding_cost < 0 or shortage_cost < 0:
        raise ValueError("holding_cost and shortage_cost must be non-negative.")
    if max_capacity < 0:
        raise ValueError("max_capacity must be non-negative.")
    if initial_stock > max_capacity:
        raise ValueError("initial_stock cannot exceed max_capacity.")

    demand = np.maximum(0, np.rint(raw_demand)).astype(int)
    horizon = len(demand)

    problem = pulp.LpProblem(
        "Supply_Chain_Optimization",
        pulp.LpMinimize,
    )

    order = pulp.LpVariable.dicts(
        "Order", range(horizon), lowBound=0, cat=pulp.LpInteger
    )
    inventory = pulp.LpVariable.dicts(
        "Inventory", range(horizon), lowBound=0, cat=pulp.LpInteger
    )
    shortage = pulp.LpVariable.dicts(
        "Shortage", range(horizon), lowBound=0, cat=pulp.LpInteger
    )

    # Objective: minimize holding cost and shortage penalty.
    problem += pulp.lpSum(
        holding_cost * inventory[t] + shortage_cost * shortage[t]
        for t in range(horizon)
    )

    # Inventory balance and warehouse-capacity constraints.
    for t in range(horizon):
        previous_inventory = initial_stock if t == 0 else inventory[t - 1]
        problem += (
            previous_inventory
            + order[t]
            - int(demand[t])
            + shortage[t]
            == inventory[t],
            f"Inventory_Balance_{t}",
        )
        problem += (
            inventory[t] <= max_capacity,
            f"Warehouse_Capacity_{t}",
        )

    # Locate and validate the CBC executable installed by cbcbox.
    solver_path = cbcbox.cbc_bin_path()
    if not solver_path or not Path(solver_path).is_file():
        raise RuntimeError(
            "CBC executable was not found. Verify cbcbox installation with "
            "python -c \"import cbcbox; print(cbcbox.cbc_bin_path())\"."
        )

    solver = pulp.COIN_CMD(path=solver_path, msg=False)
    if not solver.available():
        raise RuntimeError(
            f"CBC executable is not available to PuLP at: {solver_path}"
        )

    status_code = problem.solve(solver)
    status = pulp.LpStatus.get(status_code, str(status_code))
    if status != "Optimal":
        raise RuntimeError(
            f"Inventory optimization did not return an optimal solution. "
            f"Solver status: {status}."
        )

    def integer_value(variable, variable_name, period):
        value = variable[period].value()
        if value is None:
            raise RuntimeError(
                f"Solver returned no value for {variable_name}[{period}]."
            )
        return int(round(value))

    schedule = pd.DataFrame({
        "Forecast_Demand_Rounded": demand,
        "Recommended_Orders": [
            integer_value(order, "Order", t) for t in range(horizon)
        ],
        "Projected_Inventory": [
            integer_value(inventory, "Inventory", t) for t in range(horizon)
        ],
        "Shortage": [
            integer_value(shortage, "Shortage", t) for t in range(horizon)
        ],
    })
    return schedule


def make_optimization_figures(df, test_results):
    # Use the first seven rows of the chronological test predictions, matching
    # the seven-observation horizon in the uploaded engine.py.
    first7 = test_results.head(7).copy()
    forecasts = first7["Predicted_Demand"].to_numpy()
    schedule = solve_inventory(forecasts)
    schedule.insert(0, "Date", first7["Date"].dt.strftime("%Y-%m-%d").to_numpy())
    schedule.insert(1, "Actual_Demand", first7["Actual_Demand"].to_numpy())
    schedule.insert(2, "Predicted_Demand", forecasts)
    schedule.to_csv(DATA_DIR / "inventory_optimization_results.csv", index=False)

    # Figure 6.1: orders and ending inventory for selected seven observations.
    x = np.arange(len(schedule))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    width = 0.25
    ax.bar(x - width, schedule["Forecast_Demand_Rounded"], width, label="Forecast demand")
    ax.bar(x, schedule["Recommended_Orders"], width, label="Recommended orders")
    ax.bar(x + width, schedule["Projected_Inventory"], width, label="Ending inventory")
    ax.set_xticks(x)
    ax.set_xticklabels(schedule["Date"], rotation=30, ha="right")
    ax.set_title("Seven-Observation Inventory Replenishment Schedule")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    save_figure("figure_6_1_optimization_schedule.png")

    # Figure 6.2: optimization workflow.
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis("off")
    flow = [
        ("Forecasted demand for each period", 6.8),
        ("Set initial inventory and cost parameters", 5.5),
        ("Define integer variables: Order, Inventory, Shortage", 4.2),
        ("Minimize holding cost + shortage penalty", 2.9),
        ("Apply inventory balance and capacity constraints", 1.6),
        ("Solve with PuLP / CBC and extract schedule", 0.3),
    ]
    for text, y in flow:
        add_box(ax, (1, y), 8, 0.8, text, fontsize=9.5)
    for i in range(len(flow) - 1):
        add_arrow(ax, (5, flow[i][1]), (5, flow[i + 1][1] + 0.8))
    ax.set_title("Inventory Optimization Workflow", fontsize=14, pad=12)
    save_figure("figure_6_2_optimization_workflow.png")

    # Figure 8.2: inventory results with demand/orders bars and stock line.
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(schedule))
    ax1.bar(x - 0.18, schedule["Forecast_Demand_Rounded"], 0.36, label="Forecast demand")
    ax1.bar(x + 0.18, schedule["Recommended_Orders"], 0.36, label="Recommended orders")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Demand / order quantity (units)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(schedule["Date"], rotation=30, ha="right")
    ax2 = ax1.twinx()
    ax2.plot(x, schedule["Projected_Inventory"], marker="o", linestyle="--", label="Ending inventory")
    ax2.set_ylabel("Ending inventory (units)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.set_title("Inventory Optimization Results")
    ax1.grid(axis="y", alpha=0.2)
    save_figure("figure_8_2_inventory_results.png")

    # Figure 8.3: vary initial stock; same first-seven predicted demand and costs.
    stock_levels = [5000, 10000, 15000, 20000, 25000]
    total_orders = []
    total_ending_inventory = []
    for stock in stock_levels:
        scenario = solve_inventory(forecasts, initial_stock=stock)
        total_orders.append(scenario["Recommended_Orders"].sum())
        total_ending_inventory.append(scenario["Projected_Inventory"].sum())

    scenario_df = pd.DataFrame({
        "Initial_Stock": stock_levels,
        "Total_Recommended_Orders": total_orders,
        "Sum_of_Daily_Ending_Inventory": total_ending_inventory,
    })
    scenario_df.to_csv(DATA_DIR / "initial_stock_scenario_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(stock_levels, total_orders, marker="o", label="Total recommended orders")
    ax.set_title("Effect of Initial Inventory on Replenishment")
    ax.set_xlabel("Initial warehouse inventory (units)")
    ax.set_ylabel("Total recommended orders (units)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    save_figure("figure_8_3_initial_stock_scenarios.png")

    print("\nInventory results:")
    print(schedule.to_string(index=False))
    print("\nInitial-stock scenario results:")
    print(scenario_df.to_string(index=False))


def main():
    print("Loading processed daily dataset...")
    df = load_processed()
    print(f"Processed observations: {len(df):,}")
    print(f"Date range: {df.index.min().date()} to {df.index.max().date()}")

    make_dataset_sample()
    make_dataset_figures(df)
    make_architecture_figures()
    _, test_results, _ = train_and_export_forecasts(df)
    make_optimization_figures(df, test_results)

    print("\nAll available report figures have been generated.")
    print(f"Open this folder: {FIG_DIR}")
    print("Dashboard screenshots for Figures 7.1-7.3 must be captured from the running Streamlit app.")


if __name__ == "__main__":
    main()
