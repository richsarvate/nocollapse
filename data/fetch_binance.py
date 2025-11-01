#!/usr/bin/env python3
"""Download extended BTC data from Binance with OHLCV for feature engineering."""
import argparse
from pathlib import Path
import pandas as pd
import ccxt
from datetime import datetime, timedelta


def fetch_binance_ohlcv(symbol='BTC/USDT', timeframe='1h', days=730):
    """
    Fetch OHLCV data from Binance.
    
    Args:
        symbol: Trading pair (default BTC/USDT)
        timeframe: Candlestick interval (1m, 5m, 15m, 1h, 4h, 1d)
        days: Number of days to fetch
    
    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume
    """
    exchange = ccxt.binance({'enableRateLimit': True})
    
    # Calculate timestamps
    end_time = datetime.now()
    start_time = end_time - timedelta(days=days)
    since = int(start_time.timestamp() * 1000)  # milliseconds
    
    print(f"Fetching {symbol} {timeframe} data from {start_time.date()} to {end_time.date()}...")
    
    all_ohlcv = []
    current_since = since
    
    while True:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=current_since, limit=1000)
            if not ohlcv:
                break
            
            all_ohlcv.extend(ohlcv)
            
            # Update since to last timestamp + 1
            last_timestamp = ohlcv[-1][0]
            if last_timestamp >= int(end_time.timestamp() * 1000):
                break
            current_since = last_timestamp + 1
            
            print(f"  Fetched {len(all_ohlcv)} bars...", end='\r')
        
        except Exception as e:
            print(f"\nError: {e}")
            break
    
    print(f"\n  Total: {len(all_ohlcv)} bars")
    
    # Convert to DataFrame
    df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.sort_values('timestamp').reset_index(drop=True)
    
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--symbol', default='BTC/USDT', help='Trading pair')
    p.add_argument('--timeframe', default='1h', help='Interval: 1m, 5m, 15m, 1h, 4h, 1d')
    p.add_argument('--days', type=int, default=730, help='Days to fetch (default 730 = 2 years)')
    p.add_argument('--out', default=None, help='Output CSV path')
    args = p.parse_args()
    
    out = Path(args.out) if args.out else Path('data') / f"BTC-{args.timeframe}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    
    df = fetch_binance_ohlcv(symbol=args.symbol, timeframe=args.timeframe, days=args.days)
    
    if df.empty:
        raise SystemExit('No data returned.')
    
    df.to_csv(out, index=False)
    print(f"Saved to {out}")
    
    # Print stats
    import numpy as np
    r = np.diff(np.log(df['close'].to_numpy()))
    print(f"\nStats:")
    print(f"  Timeframe: {args.timeframe}")
    print(f"  Bars: {len(df)}")
    print(f"  Date range: {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")
    print(f"  Return std: {r.std():.6f} ({r.std()*100:.2f}%)")
    print(f"  Baseline MAE: {np.abs(r).mean():.6f}")


if __name__ == '__main__':
    main()
