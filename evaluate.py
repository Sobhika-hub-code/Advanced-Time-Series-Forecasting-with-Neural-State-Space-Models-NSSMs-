import torch
import pandas as pd
from models.nssm import NeuralSSM


def load_series(csv_path):
    df = pd.read_csv(csv_path)
    col = None

    for candidate in ["value", "y", "avg_temp"]:
        if candidate in df.columns:
            col = candidate
            break

    if col is None:
        raise RuntimeError("CSV must contain one of the columns: value, y, avg_temp")

    print("Using column:", col)
    return torch.tensor(df[col].values, dtype=torch.float32)


def evaluate_nssm(model_file, csv_path):
    device = torch.device("cpu")
    series = load_series(csv_path)

    # ------------------------
    # MUST MATCH TRAINED MODEL
    # ------------------------
    state_dim = 16      # YOUR CHECKPOINT SIZE
    hidden = 32
    obs_dim = 1

    model = NeuralSSM(state_dim=state_dim, obs_dim=obs_dim, hidden=hidden)
    model.load_state_dict(torch.load(model_file, map_location=device))
    model.eval()

    obs_seq = series.unsqueeze(-1)
    x0 = torch.zeros(state_dim)

    with torch.no_grad():
        preds = model(x0, obs_seq)

    print("Predictions shape:", preds.shape)
    print("First 10 predictions:")
    print(preds[:10])


def main():
    import argparse
    parser = argparse.ArgumentParser()

    parser.add_argument("--model-file", required=True)
    parser.add_argument("--data", default="data/synth.csv")

    args = parser.parse_args()
    evaluate_nssm(args.model_file, args.data)


if __name__ == "__main__":
    main()
