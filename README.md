# NoCollapse: Minimal Transformer for Stocks

Simplest Transformer stock prediction model that avoids collapse. Separate data download from training.

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# 1. Download data once
python data/fetch.py --ticker SPY --start 2010-01-01

# 2. Train Transformer (repeatedly, without re-downloading)
python train.py --csv data/SPY.csv
```

## Architecture

- **Causal Transformer**: 1 layer, d_model=64, 4 heads, pre-LN
- **Input**: Last 32 days of log-returns + rolling volatility
- **Output**: Next-day log-return prediction
- **Regularization**: Huber loss, AdamW with weight decay, gradient clipping, dropout, early stopping

## Usage

**Download data:**

```bash
python data/fetch.py [OPTIONS]

Options:
  --ticker SPY        # Ticker symbol (default: SPY)
  --start 2010-01-01  # Start date (default: 2010-01-01)
  --end               # End date (default: today)
  --out data/SPY.csv  # Output path (default: data/{ticker}.csv)
```

**Train model:**

```bash
python train.py [OPTIONS]

Options:
  --csv data/SPY.csv  # Path to price CSV
  --model transformer # transformer or linear (default: transformer)
  
  # Model architecture (Transformer only)
  --d_model 64        # Model dimension (default: 64)
  --n_heads 4         # Attention heads (default: 4)
  --n_layers 1        # Transformer layers (default: 1)
  --d_ff 128          # Feedforward dim (default: 128)
  --dropout 0.1       # Dropout rate (default: 0.1)
  
  # Data
  --W 32              # Window size (default: 32)
  --embargo 5         # Days between splits (default: 5)
  
  # Training
  --epochs 200        # Max epochs with early stopping (default: 200)
  --lr 1e-3           # Learning rate (default: 1e-3)
  --wd 1e-2           # Weight decay (default: 1e-2)
  --delta 1e-3        # Huber loss delta (default: 1e-3)
  --seed 42           # Random seed (default: 42)
```

## Collapse Checks

The training script automatically checks for collapse:

1. **Prediction std** must be in [0.3, 1.5]×std(validation returns)
   - Too low → predicting mean (collapsed)
   - Too high → unstable/overfit
   
2. **Test MAE** must beat baselines:
   - Predict-zero (constant)
   - Predict-last (momentum)
   
3. **Hit-rate** should be >50% over validation

## If Model Collapses

**Predictions too confident (std too high):**
```bash
python train.py --lr 5e-4 --wd 5e-2 --dropout 0.2
```

**Predictions collapse to mean (std too low):**
```bash
python train.py --lr 1e-3 --wd 1e-3 --dropout 0.05
```

**Still collapsing? Try smaller model:**
```bash
python train.py --n_layers 1 --d_model 32 --n_heads 2
```

**Or fall back to linear baseline:**
```bash
python train.py --model linear
```

## Design

See `design.md` for the full minimal Transformer design and anti-collapse principles.

## Output Example

```
Train: 2760, Val: 576, Test: 579
Model: transformer, params: 10305

Training for up to 200 epochs...
Early stopped at epoch 45

============================================================
RESULTS
============================================================
Best val loss: 0.000089

Validation:
  MAE: 0.008234
  Hit-rate: 0.524
  Pred std: 0.009876
  Target std: 0.011234

Test:
  MAE: 0.008456
  Hit-rate: 0.518
  Pred std: 0.009123

Baselines:
  Predict-zero MAE: 0.009876
  Predict-last MAE: 0.010234, Hit: 0.502

Collapse check: ✓ PASS
  (pred_std should be in [0.003370, 0.016851])

============================================================
✓ Model looks good! Beats baselines and passes collapse check.
============================================================
```
