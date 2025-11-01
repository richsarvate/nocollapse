#!/usr/bin/env python3
"""Download BTC with full OHLCV from yfinance for feature engineering."""
import argparse
from pathlib import Path
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ticker', default='BTC-USD', help='Ticker symbol')
    p.add_argument('--interval', default='1h', help='Interval: 1m, 2m, 5m, 15m, 30m, 60m, 90m, 1h, 1d, 5d, 1wk, 1mo, 3mo')
    p.add_argument('--period', default='max', help='Period: 1d, 5d, 1mo, 3mo, 6mo, 1y, 2y, 5y, 10y, ytd, max')
    p.add_argument('--days', type=int, default=None, help='Or specify days back')
    p.add_argument('--out', default=None, help='Output CSV path')
    args = p.parse_args()
    
    out = Path(args.out) if args.out else Path('data') / f"{args.ticker}-{args.interval}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    
    print(f"Downloading {args.ticker} {args.interval}...")
    
    if args.days:
        end = datetime.now()
        start = end - timedelta(days=args.days)
        df = yf.download(args.ticker, start=start, end=end, interval=args.interval, auto_adjust=False, progress=False)
    else:
        df = yf.download(args.ticker, period=args.period, interval=args.interval, auto_adjust=False, progress=False)
    
    if df.empty:
        raise SystemExit('No data returned. Check ticker, interval, or period.')
    
    # Keep OHLCV + Adj Close
    df = df[['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume']].copy()
    
    # Convert to numeric (yfinance sometimes adds ticker rows)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Drop any non-numeric rows
    df = df.dropna()
    
    df.index.name = 'timestamp'
    df.reset_index(inplace=True)
    
    df.to_csv(out, index=False)
    print(f"Saved {len(df)} bars to {out}")
    
    # Stats
    import numpy as np
    r = np.diff(np.log(df['Close'].to_numpy()))
    print(f"\nStats:")
    print(f"  Interval: {args.interval}")
    print(f"  Date range: {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")
    print(f"  Return std: {r.std():.6f} ({r.std()*100:.2f}%)")
    print(f"  Baseline MAE: {np.abs(r).mean():.6f}")


if __name__ == '__main__':
    main()
