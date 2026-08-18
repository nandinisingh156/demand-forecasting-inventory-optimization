import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import pulp

def train_and_optimize(holding_cost, shortage_cost, initial_stock):
    # Load processed daily data
    df = pd.read_csv('data/processed_daily_retail.csv', parse_dates=['Date'], index_col=False)
    df.set_index('Date', inplace=True)
    
    # Define features and target
    features = ['Demand_Lag_1', 'Demand_Lag_7', 'Rolling_Mean_7', 
                'Avg_Price', 'Price_Volume_Interaction', 'Is_Weekend']
    target = 'Total_Demand'
    
    # Train/Test Split (Temporal split)
    train_size = int(len(df) * 0.85)
    train, test = df.iloc[:train_size], df.iloc[train_size:]
    
    X_train, y_train = train[features], train[target]
    X_test, y_test = test[features], test[target]
    
    # 1. Time Series Forecasting
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Predict next 7 days
    next_7_days = X_test.head(7)
    actual_demand = y_test.head(7).values
    forecasted_demand = model.predict(next_7_days)
    
    # 2. Operations Research (Inventory Optimization via Linear Programming)
    T = len(forecasted_demand)
    order_cost = 200.0  # Fixed ordering setup cost
    max_capacity = 50000
    
    prob = pulp.LpProblem("Supply_Chain_Optimization", pulp.LpMinimize)
    
    # Variables
    Order = pulp.LpVariable.dicts("Order", range(T), lowBound=0, cat='Integer')
    Inventory = pulp.LpVariable.dicts("Inventory", range(T), lowBound=0, cat='Integer')
    Shortage = pulp.LpVariable.dicts("Shortage", range(T), lowBound=0, cat='Integer')
    
    # Objective Function
    prob += pulp.lpSum([
        (holding_cost * Inventory[t]) + (shortage_cost * Shortage[t]) for t in range(T)
    ])
    
    # Constraints
    for t in range(T):
        prev_inv = initial_stock if t == 0 else Inventory[t-1]
        prob += prev_inv + Order[t] - forecasted_demand[t] + Shortage[t] == Inventory[t]
        prob += Inventory[t] <= max_capacity
        
    prob.solve(pulp.PULP_CBC_CMD(msg=False))
    
    # Parse optimization outputs
    order_schedule = [int(Order[t].varValue) for t in range(T)]
    inventory_schedule = [int(Inventory[t].varValue) for t in range(T)]
    
    dates_str = next_7_days.index.strftime('%Y-%m-%d').tolist()
    
    return dates_str, actual_demand, forecasted_demand, order_schedule, inventory_schedule
