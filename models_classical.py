import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings

warnings.filterwarnings("ignore")


def prepare_data(df, target_col="Target", test_size=0.2):
    exclude_cols = ["Target", "Target_Return", "Date"]
    feature_cols = [c for c in df.columns if c not in exclude_cols and df[c].dtype in ["float64", "int64", "float32", "int32"]]

    X = df[feature_cols].values
    y = df[target_col].values

    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, feature_cols, scaler


def evaluate_model(y_true, y_pred, model_name):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

    results = {
        "model": model_name,
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2),
    }
    return results


def train_linear_regression(X_train, y_train, X_test, y_test):
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test, y_pred, "Linear Regression")

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="r2")
    results["CV_Mean_R2"] = round(cv_scores.mean(), 4)
    results["CV_Std_R2"] = round(cv_scores.std(), 4)

    return model, y_pred, results


def train_random_forest(X_train, y_train, X_test, y_test):
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test, y_pred, "Random Forest")

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="r2")
    results["CV_Mean_R2"] = round(cv_scores.mean(), 4)
    results["CV_Std_R2"] = round(cv_scores.std(), 4)

    importances = dict(zip(range(len(model.feature_importances_)), model.feature_importances_))
    top_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)[:10]
    results["top_features_idx"] = [f[0] for f in top_features]
    results["top_features_imp"] = [round(f[1], 4) for f in top_features]

    return model, y_pred, results


def train_xgboost(X_train, y_train, X_test, y_test):
    model = xgb.XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test, y_pred, "XGBoost")

    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X_train, y_train, cv=tscv, scoring="r2")
    results["CV_Mean_R2"] = round(cv_scores.mean(), 4)
    results["CV_Std_R2"] = round(cv_scores.std(), 4)

    importances = model.feature_importances_
    top_features = sorted(enumerate(importances), key=lambda x: x[1], reverse=True)[:10]
    results["top_features_idx"] = [f[0] for f in top_features]
    results["top_features_imp"] = [round(f[1], 4) for f in top_features]

    return model, y_pred, results


def run_all_classical_models(df, target_col="Target", test_size=0.2):
    X_train, X_test, y_train, y_test, feature_cols, scaler = prepare_data(df, target_col, test_size)

    all_results = {}
    all_predictions = {}

    lr_model, lr_pred, lr_results = train_linear_regression(X_train, y_train, X_test, y_test)
    all_results["Linear Regression"] = lr_results
    all_predictions["Linear Regression"] = lr_pred

    rf_model, rf_pred, rf_results = train_random_forest(X_train, y_train, X_test, y_test)
    all_results["Random Forest"] = rf_results
    all_predictions["Random Forest"] = rf_pred

    xgb_model, xgb_pred, xgb_results = train_xgboost(X_train, y_train, X_test, y_test)
    all_results["XGBoost"] = xgb_results
    all_predictions["XGBoost"] = xgb_pred

    comparison_df = pd.DataFrame(all_results).T
    best_model_name = comparison_df["R2"].idxmax()

    return {
        "models": {
            "Linear Regression": lr_model,
            "Random Forest": rf_model,
            "XGBoost": xgb_model,
        },
        "results": all_results,
        "predictions": all_predictions,
        "comparison": comparison_df,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "best_model": best_model_name,
    }


if __name__ == "__main__":
    df = pd.read_csv("gold_data_features.csv")
    output = run_all_classical_models(df)
    print("\nClassical models training complete!")
