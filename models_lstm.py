import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=32, num_layers=1, output_size=1, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0,
        )
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 16),
            nn.ReLU(),
            nn.Linear(16, output_size),
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


def create_sequences(X, y, seq_length=5):
    Xs, ys = [], []
    for i in range(len(X) - seq_length):
        Xs.append(X[i : i + seq_length])
        ys.append(y[i + seq_length])
    return np.array(Xs), np.array(ys)


def train_lstm(df, feature_cols, target_col="Target", seq_length=5, epochs=30, batch_size=32, lr=0.001, progress_callback=None):
    exclude_cols = ["Target", "Target_Return", "Date"]
    feature_cols_clean = [c for c in feature_cols if c not in exclude_cols]

    X = df[feature_cols_clean].values
    y = df[target_col].values

    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    split_idx = int(len(X_scaled) * 0.8)
    X_train_raw, X_test_raw = X_scaled[:split_idx], X_scaled[split_idx:]
    y_train_raw, y_test_raw = y_scaled[:split_idx], y_scaled[split_idx:]

    X_train_seq, y_train_seq = create_sequences(X_train_raw, y_train_raw, seq_length)
    X_test_seq, y_test_seq = create_sequences(X_test_raw, y_test_raw, seq_length)

    if len(X_train_seq) == 0 or len(X_test_seq) == 0:
        return {
            "model": None,
            "results": {"model": "LSTM", "MSE": 0, "RMSE": 0, "MAE": 0, "R2": 0, "MAPE": 0},
            "y_true": np.array([]),
            "y_pred": np.array([]),
            "train_losses": [],
            "val_losses": [],
            "scaler_X": scaler_X,
            "scaler_y": scaler_y,
            "seq_length": seq_length,
            "feature_cols": feature_cols_clean,
        }

    X_train_t = torch.FloatTensor(X_train_seq)
    y_train_t = torch.FloatTensor(y_train_seq)
    X_test_t = torch.FloatTensor(X_test_seq)
    y_test_t = torch.FloatTensor(y_test_seq)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)

    input_size = X_train_seq.shape[2]
    model = LSTMModel(input_size=input_size, hidden_size=32, num_layers=1, dropout=0.1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        with torch.no_grad():
            val_outputs = model(X_test_t)
            val_loss = criterion(val_outputs.squeeze(), y_test_t).item()
            val_losses.append(val_loss)

        if progress_callback:
            progress_callback(epoch + 1, epochs)

    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(X_test_t).squeeze().numpy()

    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_true = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()

    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-10))) * 100

    results = {
        "model": "LSTM",
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
        "MAPE": round(mape, 2),
    }

    return {
        "model": model,
        "results": results,
        "y_true": y_true,
        "y_pred": y_pred,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "scaler_X": scaler_X,
        "scaler_y": scaler_y,
        "seq_length": seq_length,
        "feature_cols": feature_cols_clean,
    }


if __name__ == "__main__":
    df = pd.read_csv("gold_data_features.csv")
    feature_cols = [c for c in df.columns if c not in ["Target", "Target_Return", "Date"]]
    output = train_lstm(df, feature_cols, epochs=10)
    print(f"LSTM R2={output['results']['R2']}")
