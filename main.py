
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

TEST_FRACTION = 0.2

def _prepare(df):
    d = df.copy()
    d["Date"] = pd.to_datetime(d["Date"])
    d = d.sort_values("Date").reset_index(drop=True)
    if "Trades" in d.columns:
        d["Trades"] = d["Trades"].fillna(d["Trades"].mean())
    return d


def _metrics(actual, pred):
    mae = mean_absolute_error(actual, pred)
    mse = mean_squared_error(actual, pred)
    return mae, mse, float(np.sqrt(mse))


def _forecast_figure(dates, actual, pred, title):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates, actual, label="Actual", color="blue")
    ax.plot(dates, pred, label="Predicted", color="red")
    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(True)
    return fig


def adf_report(series):
    from statsmodels.tsa.stattools import adfuller
    stat, p = adfuller(series.dropna())[:2]
    return stat, p


# ----------------------------------------------------------------- 
# Prophet  model
def Prophet_forecast(df):
    from prophet import Prophet

    d = _prepare(df)
    p = d[["Date", "Close"]].rename(columns={"Date": "ds", "Close": "y"})
    split = int(len(p) * (1 - TEST_FRACTION))
    train, test = p.iloc[:split].copy(), p.iloc[split:].copy()

    model = Prophet(daily_seasonality=False)
    model.fit(train)

    forecast = model.predict(p[["ds"]])
    test_fc = forecast.iloc[split:]
    pred = test_fc["yhat"].to_numpy()

    mae, mse, rmse = _metrics(test["y"], pred)

    fig1, ax = plt.subplots(figsize=(12, 5))
    ax.plot(train["ds"], train["y"], label="Train", color="gray", alpha=0.6)
    ax.plot(test["ds"], test["y"], label="Actual", color="blue")
    ax.plot(test["ds"], pred, label="Predicted", color="red")
    ax.fill_between(test["ds"], test_fc["yhat_lower"], test_fc["yhat_upper"],
                    color="red", alpha=0.15, label="Uncertainty")
    ax.set_title("Prophet Forecast vs Actual")
    ax.set_xlabel("Date")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(True)

    fig2 = model.plot_components(forecast)
    return mae, mse, rmse, fig1, fig2

# ----------------------------------------------------------------------
# ARIMA MODEL
def arima_forecast(df, order=(2, 1, 2)):
    from statsmodels.tsa.arima.model import ARIMA

    d = _prepare(df)
    close = d["Close"].astype(float)          
    dates = d["Date"]
    split = int(len(close) * (1 - TEST_FRACTION))
    train, test = close.iloc[:split], close.iloc[split:]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(train, order=order).fit()
        extended = fitted.append(test, refit=False)
        pred = extended.predict(start=split, end=len(close) - 1)

    mae, mse, rmse = _metrics(test, pred)
    fig1 = _forecast_figure(dates.iloc[split:], test.to_numpy(),
                            np.asarray(pred), f"ARIMA{order} one-step forecast vs Actual")
    return mae, mse, rmse, fig1


# --------------------------------------------------------------
#  tree models (RF / XGBoost)
def _make_features(df):
    d = _prepare(df).set_index("Date")
    close = d["Close"]
    ret = close.pct_change()

    X = pd.DataFrame(index=d.index)
    for lag in (1, 2, 3, 5, 10):
        X[f"ret_lag{lag}"] = ret.shift(lag)
    for w in (5, 20, 50):
        X[f"ma{w}_gap"] = (close / close.rolling(w).mean() - 1).shift(1)
    X["range_lag1"] = ((d["High"] - d["Low"]) / close).shift(1)
    X["volume_rel_lag1"] = (d["Volume"] / d["Volume"].rolling(20).mean()).shift(1)
    X["dayofweek"] = X.index.dayofweek
    X["month"] = X.index.month

    X["target_ret"] = ret
    X["prev_close"] = close.shift(1)
    X["close"] = close
    return X.dropna()


def _tree_forecast(df, model, title):
    data = _make_features(df)
    feature_cols = [c for c in data.columns
                    if c not in ("target_ret", "prev_close", "close")]
    split = int(len(data) * (1 - TEST_FRACTION))

    X_train = data[feature_cols].iloc[:split]
    X_test = data[feature_cols].iloc[split:]
    y_train = data["target_ret"].iloc[:split]
    y_test = data["target_ret"].iloc[split:]

    model.fit(X_train, y_train)
    pred_price = data["prev_close"].iloc[split:] * (1 + model.predict(X_test))
    actual = data["close"].iloc[split:]

    mae, mse, rmse = _metrics(actual, pred_price)
    fig = _forecast_figure(actual.index, actual.to_numpy(), pred_price.to_numpy(), title)
    return mae, mse, rmse, fig

# --------------------------------------------------------------------
#  RANDOM FOREST MODEL
def random_forest_forecast(df):
    from sklearn.ensemble import RandomForestRegressor
    model = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                  random_state=42, n_jobs=-1)
    return _tree_forecast(df, model, "Random Forest vs Actual data")

# --------------------------------------------------------------------
#  XGBOOST MODEL
def xgboost_forecast(df):
    from xgboost import XGBRegressor
    model = XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=4,
                         subsample=0.8, random_state=42)
    return _tree_forecast(df, model, "XGBoost vs Actual data")


# --------------------------------------------------------------------
#  LSTM MODEL
def lstm_forecast(df, n_steps=60, epochs=20):
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Sequential

    tf.random.set_seed(42)
    np.random.seed(42)

    d = _prepare(df)
    close = d["Close"].to_numpy(dtype=float).reshape(-1, 1)
    dates = d["Date"]
    split = int(len(close) * (1 - TEST_FRACTION))   # split on rows, not sequences

    scaler = MinMaxScaler().fit(close[:split])       # fit on train only
    scaled = scaler.transform(close)

    X, y = [], []
    for i in range(n_steps, len(scaled)):
        X.append(scaled[i - n_steps:i, 0])
        y.append(scaled[i, 0])
    X = np.array(X).reshape(-1, n_steps, 1)
    y = np.array(y)

    # sample j predicts row j + n_steps
    X_train, y_train = X[:split - n_steps], y[:split - n_steps]
    X_test = X[split - n_steps:]

    model = Sequential([
        Input(shape=(n_steps, 1)),
        LSTM(50, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.fit(X_train, y_train, epochs=epochs, batch_size=32,
              validation_split=0.1, verbose=0,
              callbacks=[EarlyStopping(patience=4, restore_best_weights=True)])

    pred = scaler.inverse_transform(model.predict(X_test, verbose=0)).ravel()
    actual = close[split:].ravel()

    mae, mse, rmse = _metrics(actual, pred)
    fig = _forecast_figure(dates.iloc[split:], actual, pred, "LSTM Forecast vs Actual")
    return mae, mse, rmse, fig