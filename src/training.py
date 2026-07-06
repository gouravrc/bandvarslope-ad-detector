"""Training loop, residual computation, and online retraining for the LSTM forecaster."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .enums import Training, Window


def _make_windows(a, window=Window.HISTORY):
    """Create (X, y) windows from a 1-D numpy array."""
    w = int(window)
    if len(a) <= w:
        return np.empty((0, w, 1), dtype=np.float32), np.empty((0,), dtype=np.float32)
    X = np.lib.stride_tricks.sliding_window_view(a, w)[:-1]
    y = a[w:]
    return X[:, :, None].copy(), y.copy()


def train_forecaster(model, X, y, *, epochs=Training.EPOCHS.value,
                     batch_size=Training.BATCH_SIZE.value,
                     lr=Training.LR.value,
                     device=None, verbose=True):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X), torch.from_numpy(y).unsqueeze(-1)),
        batch_size=batch_size, shuffle=True,
    )
    for ep in range(1, epochs + 1):
        model.train()
        tot = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item() * len(xb)
        if verbose and (ep == 1 or ep % 5 == 0):
            print(f"[4] epoch {ep:2d}  train_mse={tot/len(X):.5f}")
    return model, device


@torch.no_grad()
def compute_residuals(model, X, y, device):
    model.eval()
    pred = model(torch.from_numpy(X).to(device)).cpu().numpy().squeeze()
    return np.abs(pred - y)


def train_forecaster_online(model, scaled_series, *,
                            refit_every=Window.ONLINE_REFIT_EVERY,
                            refit_window=Window.ONLINE_REFIT_WINDOW,
                            history=Window.HISTORY,
                            refit_epochs=Training.ONLINE_REFIT_EPOCHS.value,
                            init_epochs=Training.EPOCHS.value,
                            batch_size=Training.BATCH_SIZE.value,
                            lr=Training.LR.value,
                            device=None, verbose=False):
    """Sliding-window online LSTM retraining.

    - Initial fit on first `refit_window` steps (init_epochs epochs).
    - Walk forward step-by-step; refit every `refit_every` steps on the most
      recent `refit_window` steps (warm-start, refit_epochs epochs).
    - Returns (residuals, refit_indices) where refit_indices marks the start
      of each training segment (including the initial fit).
    - Files shorter than `refit_window` fall back to a single fit on first 50%.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    a = np.asarray(scaled_series, dtype=np.float32)
    n = len(a)
    W = int(refit_window)
    K = int(refit_every)
    H = int(history)

    # Short-file fallback
    if n < W:
        train_end = max(H + 50, int(n * 0.50))
        X, y = _make_windows(a[:train_end])
        if len(X) < 50:
            return np.zeros(n, dtype=np.float32), []
        train_forecaster(model, X, y, epochs=init_epochs,
                         batch_size=batch_size, lr=lr, device=device, verbose=verbose)
        X_all, y_all = _make_windows(a)
        return compute_residuals(model, X_all, y_all, device), []

    # Initial fit on first W steps
    X_init, y_init = _make_windows(a[:W])
    train_forecaster(model, X_init, y_init, epochs=init_epochs,
                     batch_size=batch_size, lr=lr, device=device, verbose=verbose)

    residuals = np.zeros(n, dtype=np.float32)
    refit_indices = [H]  # first usable segment starts at H
    last_refit = W

    model.eval()
    for i in range(H, W):
        x_in = torch.from_numpy(a[i - H:i].reshape(1, H, 1)).to(device)
        pred = model(x_in).item()
        residuals[i] = abs(pred - a[i])

    for i in range(W, n):
        if i - last_refit >= K:
            X_refit, y_refit = _make_windows(a[i - W:i])
            train_forecaster(model, X_refit, y_refit, epochs=refit_epochs,
                             batch_size=batch_size, lr=lr, device=device, verbose=verbose)
            last_refit = i
            refit_indices.append(i)
            model.eval()

        x_in = torch.from_numpy(a[i - H:i].reshape(1, H, 1)).to(device)
        pred = model(x_in).item()
        residuals[i] = abs(pred - a[i])

    return residuals, refit_indices
