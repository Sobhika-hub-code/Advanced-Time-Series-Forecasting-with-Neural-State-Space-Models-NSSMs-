# ===================== nssm.py =====================
import torch
import torch.nn as nn


# ============================================================
# SIMPLE KALMAN FILTER
# ============================================================
class SimpleKalman:
    def __init__(self, state_dim, obs_dim=1, device="cpu"):
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.device = device

    def filter(self, A, C, Q, R, x0, P0, observations):
        T = observations.shape[0]
        xs = []
        P = P0

        for t in range(T):
            # predict
            x_pred = A @ x0
            P_pred = A @ P @ A.t() + Q

            # update
            y = observations[t].unsqueeze(-1)
            S = C @ P_pred @ C.t() + R

            S_inv = torch.linalg.pinv(S)
            K = P_pred @ C.t() @ S_inv

            x0 = x_pred + K @ (y - C @ x_pred)
            P = (torch.eye(self.state_dim) - K @ C) @ P_pred

            xs.append(x0.squeeze(-1))

        return torch.stack(xs, dim=0), None


# ============================================================
# NEURAL STATE-SPACE MODEL
# ============================================================
class NeuralSSM(nn.Module):
    def __init__(self, state_dim=8, obs_dim=1, hidden=32):
        super().__init__()

        self.state_dim = state_dim
        self.obs_dim = obs_dim

        self.A_net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, state_dim * state_dim)
        )

        self.C_net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, obs_dim * state_dim)
        )

        self.log_q = nn.Parameter(torch.tensor(-3.0))
        self.log_r = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x0, obs_seq):
        A = self.A_net(x0).view(self.state_dim, self.state_dim)
        C = self.C_net(x0).view(self.obs_dim, self.state_dim)

        Q = torch.eye(self.state_dim) * torch.exp(self.log_q)
        R = torch.eye(self.obs_dim) * torch.exp(self.log_r)

        kf = SimpleKalman(self.state_dim, self.obs_dim)
        xs, _ = kf.filter(A, C, Q, R, x0.unsqueeze(-1),
                          torch.eye(self.state_dim), obs_seq)

        preds = (C @ xs.unsqueeze(-1)).squeeze(-1)
        return preds


if __name__ == "__main__":
    m = NeuralSSM(state_dim=4)
    obs = torch.randn(50, 1)
    x0 = torch.randn(4)
    out = m(x0, obs)
    print("out shape =", out.shape)
