#!/usr/bin/env python3
"""Download historical prices and save to CSV once."""
import argparse
from pathlib import Path
import yfinance as yf


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ticker', default='SPY', help='Ticker symbol')
    p.add_argument('--start', default='2010-01-01', help='Start date YYYY-MM-DD')
    p.add_argument('--end', default=None, help='End date (default: today)')
    p.add_argument('--out', default=None, help='Output CSV path')
    args = p.parse_args()

    out = Path(args.out) if args.out else Path('data') / f"{args.ticker}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Downloading {args.ticker} from {args.start}...")
    df = yf.download(args.ticker, start=args.start, end=args.end, auto_adjust=True, progress=False)
    
    if df.empty:
        raise SystemExit('No data returned. Check ticker or date range.')
    
    # Write clean two-column CSV: Date,Close
    df2 = df[['Close']].copy()
    df2.index.name = 'Date'
    df2.columns = ['Close']
    df2.reset_index().to_csv(out, index=False)
    
    print(f"Saved {len(df2)} rows to {out}")


if __name__ == '__main__':
    main()
