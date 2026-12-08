import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from main import Prophet_forecast,lstm_forecast
from main import random_forest_forecast,xgboost_forecast

st.title("📈 Nifty 50 Data Analysis")

stocks = [
    "ADANIPORTS", "ASIANPAINT","AXISBANK","BAJAJ-AUTO","BAJAJFINSV","BAJFINANCE","BHARTIARTL","BPCL","BRITANNIA","CIPLA",
    "COALINDIA","DRREDDY","EICHERMOT","GAIL","GRASIM","HCLTECH","HDFC","HDFCBANK","HEROMOTOCO","HINDALCO","HINDUNILVR","ICICIBANK",
    "INDUSINDBK","INFRATEL","INFY","IOC","ITC","JSWSTEEL","KOTAKBANK","LT","MM","MARUTI","NESTLEIND","NTPC","ONGC","NIFTY50_all",
    "POWERGRID","RELIANCE","SBIN","SHREECEM","SUNPHARMA","TATAMOTORS","TATASTEEL","TCS","TECHM","TITAN","ULTRACEMCO",
    "UPI","WIPRO","ZEEL","VEDL"
]

st.sidebar.title("Select Company")

selected_stock = st.sidebar.selectbox(
    "Select Company",
    stocks
)

# Load Selected Stock Only
df = pd.read_csv(
    f"Dataset/{selected_stock}.csv"
)
df["Date"] = pd.to_datetime(
    df["Date"]
).dt.strftime("%Y-%m-%d")

st.subheader(f"{selected_stock} Dataset")

st.dataframe(
    df,
    use_container_width=True
)

rows, cols = df.shape

col1, col2 = st.columns(2)

with col1:
    # st.box("Rows", rows)
    st.metric("Rows", rows)

with col2:
    # st.box("Columns", cols)
    st.metric("Columns", cols)

col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    prophet = st.button("Prophet")

with col2:
    arima = st.button("ARIMA")

with col3:
    lstm = st.button("LSTM")

with col4:
    xgboost = st.button("XGBoost")

with col5:
    rf = st.button("Random Forest")

if prophet:
    mae, mse, rmse, fig1, fig2 = Prophet_forecast(df)

    st.subheader("Prophet Metrics")
    col1, col2, col3 = st.columns(3)

    col1.metric("MAE", round(mae,2))
    col2.metric("MSE", round(mse,2))
    col3.metric("RMSE", round(rmse,2))

    st.subheader("Forecast")
    st.pyplot(fig1)
    st.subheader("Trend and Seasonality")
    st.pyplot(fig2)

if lstm:
    mae, mse, rmse, fig1 = lstm_forecast(df)
    st.subheader("LSTM Metrics")
    col1, col2, col3 = st.columns(3)
    
    col1.metric("MAE", round(mae,2))
    col2.metric("MSE", round(mse,2))
    col3.metric("RMSE", round(rmse,2))
    
    st.subheader("Forecast")
    st.pyplot(fig1)

if xgboost:
    mae, mse, rmse, fig1 = xgboost_forecast(df)
    st.subheader("XGBoost Metrics")
    col1, col2, col3 = st.columns(3)
    
    col1.metric("MAE", round(mae,2))
    col2.metric("MSE", round(mse,2))
    col3.metric("RMSE", round(rmse,2))
    
    st.subheader("Forecast")
    st.pyplot(fig1)

if rf:
    mae, mse, rmse, fig1 = random_forest_forecast(df)
    st.subheader("Random Forest Metrics")
    col1, col2, col3 = st.columns(3)
    
    col1.metric("MAE", round(mae,2))
    col2.metric("MSE", round(mse,2))
    col3.metric("RMSE", round(rmse,2))
    
    st.subheader("Forecast")
    st.pyplot(fig1)

