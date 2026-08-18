import streamlit as st
import plotly.graph_objects as go
from engine import train_and_optimize

st.set_page_config(layout="wide", page_title="Supply Chain Analytics")
st.title("📈 Enterprise Supply Chain Forecasting & Optimization Engine")
st.markdown("Powered by **UCI Online Retail II Big Data**")

# Sidebar Configuration for Operations Research
st.sidebar.header("Optimization Cost Parameters")
holding_cost = st.sidebar.slider("Holding Cost ($/unit/day)", 0.2, 5.0, 1.0, step=0.1)
shortage_cost = st.sidebar.slider("Shortage Penalty ($/unit/day)", 5.0, 50.0, 20.0, step=1.0)
initial_stock = st.sidebar.number_input("Starting Warehouse Units", value=15000, step=1000)

# Run Pipeline
try:
    # यहां से सीधा लाइव वैल्यूज engine.py में जाएंगी और तुरंत नया आउटपुट लाएंगी
    dates, actuals, forecasts, orders, inventory = train_and_optimize(holding_cost, shortage_cost, initial_stock)
    
    # Dynamic Metrics Displays (यह स्लाइडर बदलते ही लाइव बदलेंगे)
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted 7-Day Cumulative Demand", f"{int(sum(forecasts)):,}")
    m2.metric("Optimal Recommended Orders Total", f"{sum(orders):,}")
    m3.metric("Calculated Warehouse Holding Cost", f"${sum(inventory) * holding_cost:,.2f}")
    
    # Plot Dynamic Analytics Charts
    st.subheader("Operational Execution Timeline (Next 7 Days)")
    fig = go.Figure()
    
    # रीयल-टाइम वेरिएबल्स को ग्राफ़ में जोड़ना
    fig.add_trace(go.Scatter(x=dates, y=actuals, name="Actual Demand", mode="lines+markers", line=dict(color="#FF4B4B")))
    fig.add_trace(go.Bar(x=dates, y=forecasts, name="Forecasted Demand", marker_color="#1F77B4", opacity=0.6))
    fig.add_trace(go.Bar(x=dates, y=orders, name="Optimal Purchase Orders", marker_color="#2CA02C"))
    fig.add_trace(go.Scatter(x=dates, y=inventory, name="Projected EOD Inventory", mode="lines", line=dict(dash="dash", color="#FF7F0E")))
    
    fig.update_layout(
        barmode="group", 
        xaxis_title="Date Range", 
        yaxis_title="Item Quantities", 
        legend_orientation="h"
    )
    
    # यह कमांड ग्राफ़ को स्क्रीन पर रिफ्रेश करेगी
    st.plotly_chart(fig, use_container_width=True)

except FileNotFoundError:
    st.error("❌ 'processed_daily_retail.csv' not found. Please run `python data_pipeline.py` first!")
