import pandas as pd
import numpy as np
from scipy import stats


def handle_missing_values(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear")
    df[numeric_cols] = df[numeric_cols].bfill().ffill()
    return df


def descriptive_statistics(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    stats_df = df[numeric_cols].describe()
    stats_df.loc["skewness"] = df[numeric_cols].skew()
    stats_df.loc["kurtosis"] = df[numeric_cols].kurtosis()
    stats_df.loc["median"] = df[numeric_cols].median()
    stats_df.loc["variance"] = df[numeric_cols].var()
    return stats_df


def compute_rolling_features(df, columns=None, windows=[7, 14, 30]):
    if columns is None:
        columns = [c for c in df.columns if "Close" in c]

    for col in columns:
        for w in windows:
            df[f"{col}_MA{w}"] = df[col].rolling(window=w, min_periods=1).mean()
            df[f"{col}_STD{w}"] = df[col].rolling(window=w, min_periods=1).std()
            df[f"{col}_Min{w}"] = df[col].rolling(window=w, min_periods=1).min()
            df[f"{col}_Max{w}"] = df[col].rolling(window=w, min_periods=1).max()

    return df


def compute_correlation_matrix(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    return df[numeric_cols].corr()


def detect_trends(df, column="Gold_Close"):
    result = {}
    result["overall_trend"] = "upward" if df[column].iloc[-1] > df[column].iloc[0] else "downward"
    result["period_return"] = ((df[column].iloc[-1] / df[column].iloc[0]) - 1) * 100
    result["max_price"] = df[column].max()
    result["min_price"] = df[column].min()
    result["avg_price"] = df[column].mean()
    result["volatility"] = df[column].pct_change().std() * np.sqrt(252) * 100
    result["daily_returns"] = df[column].pct_change().dropna().tolist()
    return result


def full_preprocessing_pipeline(df):
    df = handle_missing_values(df)
    desc_stats = descriptive_statistics(df)
    df = compute_rolling_features(df)
    corr_matrix = compute_correlation_matrix(df)
    trends = detect_trends(df)
    return df, desc_stats, corr_matrix, trends


if __name__ == "__main__":
    from data_collector import download_gold_data, save_data

    df = download_gold_data()
    save_data(df)

    df, desc_stats, corr_matrix, trends = full_preprocessing_pipeline(df)
    save_data(df, "gold_data_processed.csv")
    corr_matrix.to_csv("correlation_matrix.csv")
    print("\nPipeline complete!")
