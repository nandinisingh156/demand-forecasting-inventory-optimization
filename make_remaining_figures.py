"""Generate the four remaining inventory-optimization report figures.

This helper does NOT modify app.py, engine.py, or the existing figures.
It reads data/test_forecast_results.csv created by make_report_figures.py,
solves the same integer inventory formulation using SciPy/HiGHS in-process,
and writes four PNG figures plus two CSV result tables.

Run from the project folder:
    python make_remaining_figures.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
except ImportError as exc:
    raise SystemExit(
        "SciPy 1.9 or newer is required. It is normally installed with "
        "scikit-learn. Check with: python -c \"import scipy; print(scipy.__version__)\""
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIG_DIR = BASE_DIR / "report_figures"
FORECAST_FILE = DATA_DIR / "test_forecast_results.csv"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_figure(fig, filename: str) -> None:
    path = FIG_DIR / filename
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


def solve_inventory(
    forecast_values,
    initial_stock: int = 15000,
    holding_cost: float = 1.0,
    shortage_cost: float = 20.0,
    max_capacity: int = 50000,
) -> pd.DataFrame:
    """Solve the project's integer inventory model with SciPy/HiGHS.

    Objective matches the existing prototype: minimize holding cost plus
    shortage penalty. There is no purchase/order cost in the current model.
    """
    demand = np.maximum(0, np.rint(np.asarray(forecast_values, dtype=float))).astype(int)
    horizon = len(demand)
    if horizon == 0:
        raise ValueError("No forecast values were supplied to the optimizer.")
    if initial_stock < 0 or max_capacity < 0:
        raise ValueError("Initial stock and capacity must be non-negative.")

    # Variable order: [orders(0..T-1), inventory(0..T-1), shortage(0..T-1)]
    n_vars = 3 * horizon
    objective = np.zeros(n_vars, dtype=float)
    objective[horizon:2 * horizon] = float(holding_cost)
    objective[2 * horizon:3 * horizon] = float(shortage_cost)

    # Inventory balance for each period:
    # previous_inventory + order - demand + shortage = ending_inventory.
    # For t=0, previous_inventory is the supplied initial stock.
    A = np.zeros((horizon, n_vars), dtype=float)
    rhs = np.zeros(horizon, dtype=float)
    for t in range(horizon):
        A[t, t] = 1.0                         # order[t]
        A[t, horizon + t] = -1.0             # -inventory[t]
        A[t, 2 * horizon + t] = 1.0           # shortage[t]
        if t == 0:
            rhs[t] = demand[t] - int(initial_stock)
        else:
            A[t, horizon + t - 1] = 1.0       # previous inventory
            rhs[t] = demand[t]

    lower = np.zeros(n_vars, dtype=float)
    upper = np.full(n_vars, np.inf, dtype=float)
    upper[horizon:2 * horizon] = float(max_capacity)
    bounds = Bounds(lower, upper)
    integrality = np.ones(n_vars, dtype=int)
    constraints = LinearConstraint(A, rhs, rhs)

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"disp": False},
    )
    if not result.success or result.x is None:
        raise RuntimeError(
            f"SciPy/HiGHS optimization failed (status {result.status}): {result.message}"
        )

    x = np.rint(result.x).astype(int)
    orders = x[:horizon]
    inventory = x[horizon:2 * horizon]
    shortage = x[2 * horizon:3 * horizon]

    schedule = pd.DataFrame({
        "Forecast_Demand_Rounded": demand,
        "Recommended_Orders": orders,
        "Projected_Inventory": inventory,
        "Shortage": shortage,
    })
    schedule.attrs["objective_value"] = float(result.fun)
    return schedule


def make_workflow_figure() -> None:
    steps = [
        "Seven-period demand forecast",
        "Set initial inventory and cost parameters",
        "Define integer variables: orders, inventory, shortage",
        "Minimize holding cost + shortage penalty",
        "Apply inventory-balance and capacity constraints",
        "Solve integer model and extract replenishment schedule",
    ]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, len(steps) * 1.3)
    ax.axis("off")
    y_positions = list(reversed([i * 1.3 + 0.25 for i in range(len(steps))]))
    for idx, (label, y) in enumerate(zip(steps, y_positions)):
        box = plt.Rectangle(
            (1.0, y), 8.0, 0.82,
            facecolor="#eaf2f8", edgecolor="#334155", linewidth=1.3,
            joinstyle="round",
        )
        ax.add_patch(box)
        ax.text(5.0, y + 0.41, label, ha="center", va="center", fontsize=10)
        if idx < len(steps) - 1:
            ax.annotate(
                "", xy=(5.0, y_positions[idx + 1] + 0.84),
                xytext=(5.0, y - 0.03),
                arrowprops={"arrowstyle": "->", "lw": 1.4, "color": "#475569"},
            )
    ax.set_title("Inventory Optimization Workflow", fontsize=14, pad=14)
    save_figure(fig, "figure_6_2_optimization_workflow.png")


def main() -> None:
    if not FORECAST_FILE.exists():
        raise FileNotFoundError(
            f"Cannot find {FORECAST_FILE}. First run: python make_report_figures.py"
        )

    test_results = pd.read_csv(FORECAST_FILE, parse_dates=["Date"])
    required = {"Date", "Actual_Demand", "Predicted_Demand"}
    missing = required.difference(test_results.columns)
    if missing:
        raise ValueError(f"Forecast results CSV is missing columns: {sorted(missing)}")
    if len(test_results) < 7:
        raise ValueError("The forecast results file must contain at least 7 test observations.")

    # Match the existing project engine: use the first seven chronological test predictions.
    first7 = test_results.head(7).copy()
    forecasts = first7["Predicted_Demand"].to_numpy(dtype=float)
    schedule = solve_inventory(forecasts)

    schedule.insert(0, "Date", first7["Date"].dt.strftime("%Y-%m-%d").to_numpy())
    schedule.insert(1, "Actual_Demand", first7["Actual_Demand"].to_numpy())
    schedule.insert(2, "Predicted_Demand", forecasts)
    schedule.to_csv(DATA_DIR / "inventory_optimization_results.csv", index=False)

    # Figure 6.1: demand, recommended orders and ending inventory.
    x = np.arange(len(schedule))
    width = 0.25
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width, schedule["Forecast_Demand_Rounded"], width, label="Forecast demand")
    ax.bar(x, schedule["Recommended_Orders"], width, label="Recommended orders")
    ax.bar(x + width, schedule["Projected_Inventory"], width, label="Ending inventory")
    ax.set_xticks(x)
    ax.set_xticklabels(schedule["Date"], rotation=30, ha="right")
    ax.set_title("Seven-Observation Inventory Replenishment Schedule")
    ax.set_xlabel("Date")
    ax.set_ylabel("Units")
    ax.legend()
    ax.grid(axis="y", alpha=0.22)
    save_figure(fig, "figure_6_1_optimization_schedule.png")

    # Figure 6.2: workflow; no solver execution is required to draw this diagram.
    make_workflow_figure()

    # Figure 8.2: orders and demand on left axis, inventory on right axis.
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
    ax1.grid(axis="y", alpha=0.22)
    save_figure(fig, "figure_8_2_inventory_results.png")

    # Figure 8.3: vary initial stock while keeping the same forecasts and costs.
    stock_levels = [5000, 10000, 15000, 20000, 25000]
    total_orders = []
    inventory_sums = []
    for stock in stock_levels:
        scenario = solve_inventory(forecasts, initial_stock=stock)
        total_orders.append(int(scenario["Recommended_Orders"].sum()))
        inventory_sums.append(int(scenario["Projected_Inventory"].sum()))

    scenario_df = pd.DataFrame({
        "Initial_Stock": stock_levels,
        "Total_Recommended_Orders": total_orders,
        "Sum_of_Daily_Ending_Inventory": inventory_sums,
    })
    scenario_df.to_csv(DATA_DIR / "initial_stock_scenario_results.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(stock_levels, total_orders, marker="o", label="Total recommended orders")
    ax.set_title("Effect of Initial Inventory on Replenishment")
    ax.set_xlabel("Initial warehouse inventory (units)")
    ax.set_ylabel("Total recommended orders (units)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    save_figure(fig, "figure_8_3_initial_stock_scenarios.png")

    print("\nInventory optimization results (SciPy/HiGHS):")
    print(schedule.to_string(index=False))
    print("\nInitial-stock scenario results:")
    print(scenario_df.to_string(index=False))
    print(f"\nAll four remaining figures saved in: {FIG_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise
