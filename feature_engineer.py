import pandas as pd
import numpy as np


def create_lag_features(df, columns=None, lags=[1, 2, 3, 5, 7, 14]):
    if columns is None:
        columns = ["Gold_Close"]

    for col in columns:
        for lag in lags:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)
    return df


def create_return_features(df, columns=None, periods=[1, 3, 5, 7, 14]):
    if columns is None:
        columns = ["Gold_Close"]

    for col in columns:
        for p in periods:
            df[f"{col}_ret{p}d"] = df[col].pct_change(periods=p)
    return df


def create_volatility_features(df, column="Gold_Close", windows=[7, 14, 30]):
    for w in windows:
        df[f"Volatility_{w}d"] = df[column].pct_change().rolling(window=w).std()
    return df


def create_momentum_features(df, column="Gold_Close", windows=[5, 10, 20]):
    for w in windows:
        df[f"RSI_{w}"] = compute_rsi(df[column], w)
        df[f"MACD_signal_{w}"] = compute_macd(df[column], w)
    return df


def compute_rsi(series, period=14):
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.rolling(window=period, min_periods=1).mean()
    avg_loss = loss.rolling(window=period, min_periods=1).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return 100 - (100 / (1 + rs))


def compute_macd(series, signal_period=9):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=signal_period, adjust=False).mean()
    return signal


def create_date_features(df):
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df["DayOfWeek"] = df["Date"].dt.dayofweek
        df["Month"] = df["Date"].dt.month
        df["Quarter"] = df["Date"].dt.quarter
        df["DayOfYear"] = df["Date"].dt.dayofyear
    return df


def create_target_column(df, column="Gold_Close", horizon=1):
    df["Target"] = df[column].shift(-horizon)
    df["Target_Return"] = df[column].pct_change(periods=horizon).shift(-horizon)
    return df


def full_feature_engineering(df):
    df = create_date_features(df)
    df = create_lag_features(df, columns=["Gold_Close"], lags=[1, 2, 3, 5, 7, 14])
    df = create_return_features(df, columns=["Gold_Close"], periods=[1, 3, 5, 7, 14])
    df = create_volatility_features(df)
    df = create_momentum_features(df)
    df = create_target_column(df)
    df = df.dropna()
    return df


if __name__ == "__main__":
    from data_collector import load_data

    df = load_data("gold_data_processed.csv")
    df = full_feature_engineering(df)
    df.to_csv("gold_data_features.csv", index=False)
    print("\nFeature engineering complete!")
