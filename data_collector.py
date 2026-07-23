import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os


def download_gold_data(lookback_days=730):
    end = datetime.now()
    start = end - timedelta(days=lookback_days)

    try:
        gold = yf.download("GC=F", start=start, end=end, progress=False)
        silver = yf.download("SI=F", start=start, end=end, progress=False)
        oil = yf.download("CL=F", start=start, end=end, progress=False)

        if gold.empty:
            raise ValueError("Empty data")

        df = pd.DataFrame(index=gold.index)
        df["Gold_Close"] = gold["Close"].values
        df["Gold_Open"] = gold["Open"].values
        df["Gold_High"] = gold["High"].values
        df["Gold_Low"] = gold["Low"].values
        df["Gold_Volume"] = gold["Volume"].values

        if not silver.empty:
            df["Silver_Close"] = silver["Close"].reindex(df.index).values
        if not oil.empty:
            df["Oil_Close"] = oil["Close"].reindex(df.index).values

        df.index.name = "Date"
        df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
        return df

    except Exception as e:
        print(f"Download failed: {e}")
        existing = "gold_data.csv"
        if os.path.exists(existing):
            print(f"Loading existing data from {existing}")
            return load_data(existing)
        raise


def save_data(df, path="gold_data.csv"):
    df.to_csv(path, index=False)


def load_data(path="gold_data.csv"):
    df = pd.read_csv(path, parse_dates=["Date"])
    return df


if __name__ == "__main__":
    print("Downloading gold data...")
    df = download_gold_data()
    save_data(df)
    print(f"Shape: {df.shape}")
