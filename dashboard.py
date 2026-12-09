"""Standalone Streamlit dashboard for the Enterprise Supply Chain project.

Run from the project root:
    python -m streamlit run dashboard.py

This file is deliberately separate from the existing app.py and engine.py.
It reads data/processed_daily_retail.csv and uses SciPy/HiGHS for the
integer inventory optimisation, so it does not launch the blocked CBC exe.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
except ImportError as exc:  # Give a useful message in the dashboard.
    raise SystemExit(
        "SciPy is required. Install it with: python -m pip install scipy"
    ) from exc

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "processed_daily_retail.csv"
FEATURES = [
    "Demand_Lag_1",
    "Demand_Lag_7",
    "Rolling_Mean_7",
    "Avg_Price",
    "Price_Volume_Interaction",
    "Is_Weekend",
]
TARGET = "Total_Demand"
MAX_CAPACITY = 50_000

st.set_page_config(
    page_title="Supply Chain Analytics",
    page_icon="📦",
    layout="wide",
)

# A light, restrained style that works with either Streamlit theme.
st.title("📦 Enterprise Supply Chain Forecasting & Optimization Engine")
st.caption("Demand forecasting • Integer inventory optimisation • Scenario analysis")


@st.cache_data(show_spinner="Loading the processed retail dataset and training the model...")
def load_and_forecast(file_path: str, file_mtime: float):
    """Load processed data, train chronological model, and predict test data."""
    del file_mtime  # Included in the cache key so edits to the CSV refresh data.
    df = pd.read_csv(file_path, parse_dates=["Date"])
    missing = [c for c in ["Date", TARGET, *FEATURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Processed CSV is missing required columns: {missing}")
    df = df.sort_values("Date").set_index("Date")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET, *FEATURES])
    if len(df) < 30:
        raise ValueError("Not enough processed daily rows. Run data_pipeline_corrected.py first.")

    split = int(len(df) * 0.85)
    train, test = df.iloc[:split], df.iloc[split:]
    if len(test) < 7:
        raise ValueError("The test period contains fewer than seven rows.")

    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(train[FEATURES], train[TARGET])
    predictions = model.predict(test[FEATURES])

    test_results = pd.DataFrame(
        {
            "Date": test.index,
            "Actual_Demand": test[TARGET].to_numpy(),
            "Predicted_Demand": predictions,
            "Error": test[TARGET].to_numpy() - predictions,
        }
    )
    y_true = test[TARGET].to_numpy()
    y_pred = predictions
    nonzero = y_true != 0
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100)
        if nonzero.any()
        else np.nan
    )
    metrics = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": mape,
        "R2": float(r2_score(y_true, y_pred)),
    }
    importance = pd.DataFrame(
        {"Feature": FEATURES, "Importance": model.feature_importances_}
    ).sort_values("Importance", ascending=True)
    return df, test_results, metrics, importance


def solve_inventory(
    forecast_values: np.ndarray,
    initial_stock: int,
    holding_cost: float,
    shortage_cost: float,
    capacity: int = MAX_CAPACITY,
) -> pd.DataFrame:
    """Solve the project's integer inventory balance using SciPy/HiGHS.

    Decision vector order: [orders(0:T), inventory(0:T), shortage(0:T)].
    Objective includes holding and shortage costs, matching the current
    project formulation. No procurement/order cost is included.
    """
    demand = np.maximum(0, np.rint(np.asarray(forecast_values))).astype(int)
    horizon = len(demand)
    if horizon == 0:
        raise ValueError("Forecast horizon is empty.")
    if initial_stock < 0 or initial_stock > capacity:
        raise ValueError(f"Starting stock must be between 0 and {capacity:,} units.")

    # Minimise holding_cost * inventory + shortage_cost * shortage.
    c = np.concatenate(
        [
            np.zeros(horizon),
            np.full(horizon, holding_cost),
            np.full(horizon, shortage_cost),
        ]
    )

    # One inventory-balance equality per period.
    # I[t] - Q[t] - S[t] - I[t-1] = -D[t],
    # with initial_stock substituted for I[-1] in period zero.
    a = np.zeros((horizon, 3 * horizon), dtype=float)
    rhs = np.zeros(horizon, dtype=float)
    for t in range(horizon):
        q_idx = t
        i_idx = horizon + t
        s_idx = 2 * horizon + t
        a[t, q_idx] = -1.0
        a[t, i_idx] = 1.0
        a[t, s_idx] = -1.0
        if t == 0:
            rhs[t] = initial_stock - demand[t]
        else:
            a[t, horizon + t - 1] = -1.0
            rhs[t] = -demand[t]

    lower = np.zeros(3 * horizon)
    upper = np.full(3 * horizon, np.inf)
    upper[horizon : 2 * horizon] = capacity
    result = milp(
        c=c,
        integrality=np.ones(3 * horizon, dtype=int),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(a, rhs, rhs),
        options={"disp": False},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"Inventory optimisation failed: {result.message}")

    q = np.rint(result.x[:horizon]).astype(int)
    inv = np.rint(result.x[horizon : 2 * horizon]).astype(int)
    short = np.rint(result.x[2 * horizon :]).astype(int)
    schedule = pd.DataFrame(
        {
            "Forecast_Demand": demand,
            "Recommended_Orders": q,
            "Projected_Inventory": inv,
            "Shortage": short,
        }
    )
    schedule.attrs["objective_value"] = float(result.fun)
    return schedule


def money(value: float) -> str:
    return f"${value:,.2f}"


if not DATA_FILE.exists():
    st.error("Processed dataset not found: data/processed_daily_retail.csv")
    st.info("First run: python data_pipeline_corrected.py")
    st.stop()

try:
    df, test_results, metrics, importance = load_and_forecast(
        str(DATA_FILE), DATA_FILE.stat().st_mtime
    )
except Exception as exc:
    st.error(f"Could not prepare the forecasting model: {exc}")
    st.stop()

# Sidebar parameters.
st.sidebar.header("Inventory scenario settings")
holding_cost = st.sidebar.slider(
    "Holding cost ($/unit/day)", min_value=0.2, max_value=5.0,
    value=1.0, step=0.1,
)
shortage_cost = st.sidebar.slider(
    "Shortage penalty ($/unit/day)", min_value=5.0, max_value=50.0,
    value=20.0, step=1.0,
)
initial_stock = st.sidebar.number_input(
    "Starting warehouse stock (units)", min_value=0,
    max_value=MAX_CAPACITY, value=15000, step=1000,
)
st.sidebar.caption("Maximum ending inventory: 50,000 units")
st.sidebar.divider()
st.sidebar.caption("Forecast evaluation uses the chronological 15% test split. The optimisation preview uses its first seven observations.")

# The original engine previews the first seven observations in its test set.
preview = test_results.head(7).copy()
try:
    schedule = solve_inventory(
        preview["Predicted_Demand"].to_numpy(),
        int(initial_stock),
        float(holding_cost),
        float(shortage_cost),
    )
except Exception as exc:
    st.error(f"Inventory optimisation could not be completed: {exc}")
    st.stop()

schedule.insert(0, "Date", preview["Date"].dt.strftime("%Y-%m-%d").to_numpy())
schedule.insert(1, "Actual_Demand", preview["Actual_Demand"].to_numpy())
schedule.insert(2, "Predicted_Demand", preview["Predicted_Demand"].to_numpy())

holding_total = float(holding_cost * schedule["Projected_Inventory"].sum())
shortage_total = float(shortage_cost * schedule["Shortage"].sum())
objective_total = holding_total + shortage_total

# Top-level KPI cards.
st.subheader("Operational overview")
k1, k2, k3, k4 = st.columns(4)
k1.metric("7-observation forecast demand", f"{schedule['Predicted_Demand'].sum():,.0f}")
k2.metric("Recommended orders", f"{schedule['Recommended_Orders'].sum():,}")
k3.metric("Holding-cost component", money(holding_total))
k4.metric("Shortage-cost component", money(shortage_total))

# Tabs keep the page compact and easy to navigate.
tab_overview, tab_forecast, tab_inventory, tab_scenarios = st.tabs(
    ["Overview", "Demand forecast", "Inventory optimisation", "Scenario analysis"]
)

with tab_overview:
    left, right = st.columns([1.5, 1])
    with left:
        st.markdown("#### Forecast and replenishment timeline")
        fig = go.Figure()
        fig.add_trace(go.Bar(x=schedule["Date"], y=schedule["Predicted_Demand"], name="Forecast demand"))
        fig.add_trace(go.Bar(x=schedule["Date"], y=schedule["Recommended_Orders"], name="Recommended orders"))
        fig.add_trace(
            go.Scatter(
                x=schedule["Date"], y=schedule["Projected_Inventory"],
                name="Ending inventory", mode="lines+markers", yaxis="y2",
            )
        )
        fig.update_layout(
            barmode="group", height=420, xaxis_title="Test observation date",
            yaxis_title="Demand / order units",
            yaxis2=dict(title="Ending inventory (units)", overlaying="y", side="right"),
            legend=dict(orientation="h", y=1.12), margin=dict(t=45, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.markdown("#### Model evaluation (entire test period)")
        st.metric("MAE", f"{metrics['MAE']:,.2f}")
        st.metric("RMSE", f"{metrics['RMSE']:,.2f}")
        st.metric("MAPE (non-zero actuals)", "N/A" if np.isnan(metrics["MAPE"]) else f"{metrics['MAPE']:.2f}%")
        st.metric("R²", f"{metrics['R2']:.4f}")
        st.caption("These metrics evaluate the full chronological test set; the order schedule uses only its first seven observations.")
    st.info(
        "Model scope: this is a seven-observation preview from the historical test period, "
        "not a forecast for seven dates beyond the last date in the dataset."
    )

with tab_forecast:
    st.markdown("#### Actual versus predicted demand")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=test_results["Date"], y=test_results["Actual_Demand"], name="Actual demand", mode="lines"))
    fig.add_trace(go.Scatter(x=test_results["Date"], y=test_results["Predicted_Demand"], name="Predicted demand", mode="lines"))
    fig.update_layout(height=450, xaxis_title="Date", yaxis_title="Demand (units)", legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Random Forest feature importance")
    imp_plot = importance.sort_values("Importance", ascending=True)
    fig_imp = go.Figure(go.Bar(x=imp_plot["Importance"], y=imp_plot["Feature"], orientation="h"))
    fig_imp.update_layout(height=350, xaxis_title="Importance", yaxis_title="Feature")
    st.plotly_chart(fig_imp, use_container_width=True)

with tab_inventory:
    st.markdown("#### Seven-observation inventory schedule")
    st.dataframe(schedule, use_container_width=True, hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total holding cost", money(holding_total))
    c2.metric("Total shortage penalty", money(shortage_total))
    c3.metric("Objective value", money(objective_total))
    csv_bytes = schedule.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download inventory schedule (CSV)", data=csv_bytes,
        file_name="inventory_optimization_results.csv", mime="text/csv",
    )
    st.caption(
        "The objective currently includes holding and shortage costs only. "
        "Purchase/ordering cost is not included in this prototype formulation."
    )

with tab_scenarios:
    st.markdown("#### Effect of starting inventory")
    stock_levels = sorted(set([0, 5000, 10000, 15000, 20000, 25000, int(initial_stock)]))
    scenario_rows = []
    for stock in stock_levels:
        result = solve_inventory(
            preview["Predicted_Demand"].to_numpy(), stock,
            float(holding_cost), float(shortage_cost),
        )
        scenario_rows.append(
            {
                "Starting stock": stock,
                "Total recommended orders": int(result["Recommended_Orders"].sum()),
                "Sum of ending inventory": int(result["Projected_Inventory"].sum()),
                "Total shortage units": int(result["Shortage"].sum()),
            }
        )
    scenario_df = pd.DataFrame(scenario_rows).sort_values("Starting stock")
    fig_s = go.Figure()
    fig_s.add_trace(go.Scatter(
        x=scenario_df["Starting stock"], y=scenario_df["Total recommended orders"],
        mode="lines+markers", name="Total recommended orders",
    ))
    fig_s.update_layout(height=380, xaxis_title="Starting warehouse stock (units)", yaxis_title="Total orders (units)")
    st.plotly_chart(fig_s, use_container_width=True)
    st.dataframe(scenario_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download scenario results (CSV)",
        data=scenario_df.to_csv(index=False).encode("utf-8"),
        file_name="inventory_scenario_results.csv",
        mime="text/csv",
    )

st.divider()
st.caption("Enterprise Supply Chain Forecasting & Optimization Engine | Academic prototype")
