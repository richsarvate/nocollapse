"""Feature engineering and leakage-safe splits."""
import numpy as np
import pandas as pd


def load_windows(csv_path, W=32, embargo=5):
    """
    Load CSV, compute log-returns + rolling vol, build windows, split with embargo.
    
    Returns:
        Xtr, ytr, Xva, yva, Xte, yte, prev_val, prev_test
        X shape: [samples, W, 2] for Transformer (sequence of [r, vol] pairs)
        All standardized using train stats only.
        prev_val/prev_test = r[t-1] for naive baseline.
    """
    # Load prices
    df = pd.read_csv(csv_path, parse_dates=['Date'])
    prices = df['Close'].to_numpy()
    
    # Compute log-returns
    r = np.diff(np.log(prices))
    
    # Rolling 10-day std (causal)
    vol = pd.Series(r).rolling(10, min_periods=1).std().fillna(0.0).to_numpy()
    
    # Build windows: X=[r, vol] over W steps as sequence, y=r[t]
    X, y, prev = [], [], []
    for t in range(W, len(r)):
        # Stack [r, vol] as [W, 2] for Transformer
        seq = np.stack([r[t-W:t], vol[t-W:t]], axis=1)
        X.append(seq)
        y.append(r[t])
        prev.append(r[t-1])
    
    X = np.array(X, dtype=np.float32)  # [samples, W, 2]
    y = np.array(y, dtype=np.float32)
    prev = np.array(prev, dtype=np.float32)
    
    # Split: 70/15/15 with embargo
    n = len(y)
    tr_end = int(0.70 * n)
    va_end = int(0.85 * n)
    
    Xtr, ytr = X[:tr_end], y[:tr_end]
    Xva, yva = X[tr_end+embargo:va_end], y[tr_end+embargo:va_end]
    Xte, yte = X[va_end+embargo:], y[va_end+embargo:]
    prev_val = prev[tr_end+embargo:va_end]
    prev_test = prev[va_end+embargo:]
    
    # Z-score by train stats only (across all features and time)
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    std = Xtr.std(axis=(0, 1), keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / std
    Xva = (Xva - mu) / std
    Xte = (Xte - mu) / std
    
    return Xtr, ytr, Xva, yva, Xte, yte, prev_val, prev_test
