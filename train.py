# ===================== train.py =====================
import argparse
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from models.nssm import NeuralSSM


# ============================================================
# AUTO-DETECT COLUMN
# ============================================================
def load_series(csv_path: str):
    df = pd.read_csv(csv_path)
    numeric_cols = df.select_dtypes(include=["number"]).columns

    if len(numeric_cols) == 0:
        raise RuntimeError("CSV has NO numeric columns.")

    col = numeric_cols[0]
    print(f"Using column: {col}")

    return df[col].values.astype(float)


# ============================================================
# DATASET
# ============================================================
class TimeSeriesDataset(Dataset):
    def __init__(self, series, seq_len):
        self.X = []
        self.Y = []
        for i in range(len(series) - seq_len):
            self.X.append(series[i:i+seq_len])
            self.Y.append(series[i+seq_len])

        import numpy as np
        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.Y = torch.tensor(np.array(self.Y), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


# ============================================================
# TRAINING LOOP (CORRECTED)
# ============================================================
def train_nssm(args):
    series = load_series(args.data)

    dataset = TimeSeriesDataset(series, args.seq_len)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = NeuralSSM(state_dim=16, obs_dim=1, hidden=32).to(device)
    criterion = nn.MSELoss()
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)

    print("Training started...")

    for epoch in range(args.epochs):
        total_loss = 0.0

        for X_batch, y_batch in loader:
            batch_loss = 0.0

            # process each sample individually
            for X, y in zip(X_batch, y_batch):
                X = X.to(device).unsqueeze(-1)   # (seq_len, 1)
                y = y.to(device)

                x0 = torch.zeros(16, device=device)

                preds = model(x0, X)             # output (seq_len, 1)
                pred_last = preds[-1, 0]         # final prediction

                loss = criterion(pred_last, y)
                batch_loss += loss

            batch_loss /= len(X_batch)

            optim.zero_grad()
            batch_loss.backward()
            optim.step()

            total_loss += batch_loss.item()

        print(f"Epoch {epoch+1}/{args.epochs}  Loss={total_loss:.4f}")

    torch.save(model.state_dict(), "nssm_model.pth")
    print("Model saved: nssm_model.pth")


# ============================================================
# MAIN
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="synth.csv")
    parser.add_argument("--seq_len", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)

    args = parser.parse_args()
    train_nssm(args)


if __name__ == "__main__":
    main()
