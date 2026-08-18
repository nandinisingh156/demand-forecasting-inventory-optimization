import pandas as pd
import numpy as np

def process_uci_data():
    print("Reading raw data (this might take a few seconds)...")
    # Load dataset (adjust column names if they vary slightly in your CSV version)
    df = pd.read_excel('data/online_retail_II.xlsx')

    
    # 1. Clean Data
    df.dropna(subset=['Customer ID', 'InvoiceDate'], inplace=True)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['Date'] = df['InvoiceDate'].dt.date
    
    # Remove cancellations (Invoice codes starting with 'C')
    df = df[~df['Invoice'].astype(str).str.startswith('C')]
    # Remove bad data entries
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
    
    # 2. Multivariate Aggregation (Group by Date)
    print("Aggregating 1 million rows into daily matrix...")
    daily_df = df.groupby('Date').agg(
        Total_Demand=('Quantity', 'sum'),
        Avg_Price=('Price', 'mean'),
        Unique_Customers=('Customer ID', 'nunique'),
        Total_Transactions=('Invoice', 'nunique')
    ).reset_index()
    
    daily_df['Date'] = pd.to_datetime(daily_df['Date'])
    daily_df.set_index('Date', inplace=True)
    
    # Fill missing dates in timeline if any exist
    daily_df = daily_df.asfreq('D', method='pad')
    
    # 3. Feature Engineering (Time Series Lags + Multivariate Interactions)
    daily_df['Demand_Lag_1'] = daily_df['Total_Demand'].shift(1)
    daily_df['Demand_Lag_7'] = daily_df['Total_Demand'].shift(7)
    daily_df['Rolling_Mean_7'] = daily_df['Total_Demand'].shift(1).rolling(7).mean()
    daily_df['Price_Volume_Interaction'] = daily_df['Avg_Price'] * daily_df['Total_Transactions']
    daily_df['Is_Weekend'] = daily_df.index.dayofweek.isin([5, 6]).astype(int)
    
    daily_df.dropna(inplace=True)
    
    # Save the processed dataset
    daily_df.to_csv('data/processed_daily_retail.csv')
    print("✅ Processed dataset saved to 'data/processed_daily_retail.csv'")

if __name__ == "__main__":
    process_uci_data()
