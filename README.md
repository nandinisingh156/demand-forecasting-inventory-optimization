# 📈 Enterprise Supply Chain Forecasting & Optimization Engine

An end-to-end Data Science and Operations Research framework designed to solve warehouse stock management inefficiencies. This system processes over **1 Million raw transaction logs** from the UCI Online Retail II dataset, applies multivariate feature engineering, forecasts a 7-day demand matrix, and utilizes mathematical optimization to find the most cost-effective inventory replenishment schedules.

---

## 🚀 Core Architecture & Methodologies

This project bridges data analysis and prescriptive modeling across four key domains:

*   **Big Data Processing (Python)**: Aggregates, cleans, and restructures more than 1 million row transactional patterns into stable daily time series frequencies.
*   **Multivariate Feature Engineering**: Extracts temporal characteristics (`Is_Weekend`, rolling metrics) and maps interaction constraints (e.g., price and volume coefficients).
*   **Time Series Predictive Modeling**: Fits an enterprise-grade forecasting regressor to evaluate historical variance and predict upcoming continuous demand horizons.
*   **Operations Research (Prescriptive Optimization)**: Leverages Mixed-Integer Linear Programming via the `PuLP` module to calculate optimization schedules that balance trade-offs between holding overheads and customer shortage risks.

---

## 🛠️ Project Structure
```text
demand_optimizer/
├── data/
│   └── online_retail_II.xlsx      # Raw Big Data Source
│   └── processed_daily_retail.csv # Aggregated Time-Series File
├── data_pipeline.py               # ETL Pipeline & Feature Engineering
├── engine.py                      # Forecast Model & PuLP LP Math Solver
├── app.py                         # Streamlit Dashboard Presentation UI
├── requirements.txt               # System Dependencies
└── README.md                      # Technical Documentation
```

---

## 💻 Installation & Quickstart

### 1. Setup Environment
Clone the repository and install all strict enterprise library dependencies:
```bash
pip install -r requirements.txt
```

### 2. Execute Data Aggregation Pipeline
Run the ETL pipeline script to compress, clean, and map the transactional logs into a clean time series format:
```bash
python data_pipeline.py
```

### 3. Launch the Interactive Analytical Controls
Boot up the Streamlit engine platform to run dynamic real-time scenario tests in your web browser:
```bash
python -m streamlit run app.py
```

---

## 📊 Business Intelligence & Scenario Insights
*   **The Stocking Threshold Dilemma**: When starting units are low relative to demand, the mathematical solver overrides holding costs to maximize stock input—protecting the business from high customer shortage penalties.
*   **Just-in-Time Optimization**: Increasing warehouse starting assets allows users to shift parameters; higher simulated holding costs immediately signal the system to restrict production flows to avoid dead-stock overheads.
