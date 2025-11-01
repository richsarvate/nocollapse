"""Enhanced feature engineering with OHLCV data for crypto prediction."""
import numpy as np
import pandas as pd


def build_features_ohlcv(df):
    """
    Build rich feature set from OHLCV data (leakage-safe).
    
    Features:
    - Log returns (close)
    - High-low range (volatility proxy)
    - Volume (normalized)
    - VWAP deviation
    - Momentum (5/10/20 periods)
    - RSI-like oscillator
    - Volume-weighted volatility
    
    All computed causally (no future leakage).
    """
    # Core price features
    r = np.log(df['Close'] / df['Close'].shift(1))  # log return
    h = np.log(df['High'] / df['Low'])  # high-low range (realized vol proxy)
    
    # Volume (log and normalize later)
    vol = np.log(df['Volume'] + 1)  # +1 to avoid log(0)
    
    # VWAP deviation
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    vwap = (typical_price * df['Volume']).rolling(20).sum() / df['Volume'].rolling(20).sum()
    vwap_dev = np.log(df['Close'] / vwap)
    
    # Momentum features (various horizons)
    mom_5 = df['Close'].pct_change(5)
    mom_10 = df['Close'].pct_change(10)
    mom_20 = df['Close'].pct_change(20)
    
    # RSI-like: ratio of recent up moves to total moves
    delta = df['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-10)
    rsi_norm = rs / (1 + rs)  # normalize to [0, 1]
    
    # Rolling volatility (std of returns)
    rvol = r.rolling(10).std()
    
    # Volume-weighted volatility
    vol_weight = df['Volume'] / df['Volume'].rolling(20).mean()
    vw_vol = rvol * vol_weight
    
    # Stack features
    features = pd.DataFrame({
        'r': r,
        'hl_range': h,
        'volume': vol,
        'vwap_dev': vwap_dev,
        'mom_5': mom_5,
        'mom_10': mom_10,
        'mom_20': mom_20,
        'rsi': rsi_norm,
        'rvol': rvol,
        'vw_vol': vw_vol
    })
    
    return features


def load_windows_ohlcv(csv_path, W=32, embargo=5):
    """
    Load OHLCV CSV, build enhanced features, create windows, split with embargo.
    
    Returns:
        Xtr, ytr, Xva, yva, Xte, yte, prev_val, prev_test
        X shape: [samples, W, n_features]
    """
    # Load OHLCV
    df = pd.read_csv(csv_path, parse_dates=['timestamp'])
    
    # Force numeric columns
    for col in ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df = df.dropna()  # Drop any rows with bad data
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    # Build features
    features = build_features_ohlcv(df)
    
    # Drop NaN rows (from rolling/pct_change)
    features = features.dropna()
    df = df.iloc[features.index]
    
    # Target: next-period log return
    r = features['r'].to_numpy()
    feat_array = features.to_numpy()
    
    # Build windows
    X, y, prev = [], [], []
    for t in range(W, len(feat_array)):
        X.append(feat_array[t-W:t, :])  # [W, n_features]
        y.append(r[t])
        prev.append(r[t-1])
    
    X = np.array(X, dtype=np.float32)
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
    
    # Z-score by train stats (per feature across all time)
    mu = Xtr.mean(axis=(0, 1), keepdims=True)
    std = Xtr.std(axis=(0, 1), keepdims=True) + 1e-8
    Xtr = (Xtr - mu) / std
    Xva = (Xva - mu) / std
    Xte = (Xte - mu) / std
    
    print(f"Features: {features.columns.tolist()}")
    print(f"Feature count: {X.shape[2]}")
    
    return Xtr, ytr, Xva, yva, Xte, yte, prev_val, prev_test
