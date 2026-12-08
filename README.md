# 📈 Nifty 50 Stock Analysis & Forecasting Dashboard

An interactive Streamlit app for exploring Nifty 50 stock data and comparing five time-series and machine-learning forecasting models on the closing price.

## Features

- Pick a company from the sidebar and browse its historical dataset (rows, columns, full table)
- Stationarity check (ADF test) on the closing price and its first difference
- Five forecasting models, each evaluated on a held-out test set (last 20% of the data):
  - **Prophet**: forecast plot plus trend and seasonality components
  - **ARIMA**: one-step-ahead forecast
  - **LSTM**: 60-day look-back window
  - **XGBoost**
  - **Random Forest**
- Metrics for every model: **MAE, MSE, RMSE**
- Results are cached, so re-selecting a model you already ran is instant

## Project Structure

```
.
├── Dashboard.py        # Streamlit UI
├── main.py             # Data preparation, models, metrics and plots
├── requirements.txt
├── README.md
└── Dataset/
    ├── TCS.csv
    ├── INFY.csv
    ├── HDFC.csv
    ├── RELIANCE.csv
    └── ...             # any other Nifty 50 stock CSVs
```

The dashboard lists every `.csv` file in `Dataset/` automatically (except `NIFTY50_all` and `stock_metadata`).

## Dataset

Daily data from the Kaggle dataset **"Nifty-50 Stock Market Data (2000–2021)"**. Each CSV is expected to contain at least:

`Date, Symbol, Series, Prev Close, Open, High, Low, Last, Close, VWAP, Volume, Turnover, Trades, Deliverable Volume, %Deliverble`

Place the stock CSV files in a folder named `Dataset/` next to `Dashboard.py`. Note that the file for ICICI Bank is named `ICICIBANK.csv` in this dataset.

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. (Recommended) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
streamlit run Dashboard.py
```

Then open the URL shown in the terminal (usually http://localhost:8501):

1. Select a company in the sidebar.
2. Choose a model.
3. Click **Run forecast**.

LSTM and Prophet take longer on the first run; later runs for the same stock and model come from the cache.

## How the Models Work

| Model | Approach |
|-------|----------|
| Prophet | Trained on the first 80% of dates, predicts on the real trading dates of the test period |
| ARIMA | Order (2,1,2), fitted on the training set, then one-step-ahead predictions over the test set |
| LSTM | 2 LSTM layers (50 units) with dropout, 60-day windows, MinMax scaler fitted on training data only |
| Random Forest / XGBoost | Predict the next-day **return** from lagged returns, moving-average gaps, volume and range ratios, and calendar features, then convert it back to a price |

All features are built only from information available **before** the predicted day, to avoid data leakage.

## Evaluation

Models are evaluated on the last 20% of the data (chronological split, no shuffling). Metrics are computed on the closing price scale.

## Limitations

- Most models make **one-step-ahead** predictions, which look accurate because stock prices change little from day to day. Always compare against the naive baseline ("tomorrow = today").
- A single train/test split is used. Walk-forward validation would give a more reliable estimate.
- This project is for **learning and demonstration only**. It is not financial advice and should not be used for trading decisions.

## Ideas for Future Work

- Naive baseline and direction-accuracy metrics
- Walk-forward cross-validation (`TimeSeriesSplit`)
- Automatic ARIMA order selection (`pmdarima.auto_arima`)
- Multi-step future forecasts (e.g. next 30 days)
- Hyperparameter tuning for XGBoost and LSTM
- Model comparison table across all five models

## Tech Stack

Python · Streamlit · pandas · NumPy · Matplotlib · scikit-learn · statsmodels · Prophet · XGBoost · TensorFlow/Keras

## License

Add your license here (e.g. MIT).
