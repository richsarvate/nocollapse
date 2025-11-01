# NoCollapse: Minimal Transformer Design

Goal: Simplest Transformer stock prediction model that avoids collapse.

## Why Transformers collapse on stocks

1. **Attention learns trivial patterns** (attends to mean/last value only).
2. **Leakage from future** if mask isn't causal.
3. **Over-capacity** → memorize recent regime, fail out-of-sample.
4. **Unstable targets** (prices) → non-stationary gradients.

## Core principles (anti-collapse)

- **Targets**: 1-step log-return r_t = ln(P_t/P_{t-1}); never prices.
- **Causal mask**: Each position attends only to past (no future leakage).
- **Tiny capacity**: 1-2 layers, d_model=64-128, 2-4 heads.
- **Pre-LN**: Layer norm before attention/FFN (stable gradients).
- **No positional encoding**: For short windows (W≈32), learned position or none works; absolute PE can hurt stationarity.
- **Regularization**: Weight decay, dropout, gradient clipping, early stopping.
- **Leakage-free splits**: Walk-forward with embargo between train/val/test.

## Architecture (minimal)

```
Input: [batch, seq=W, features=2]  # r and vol over W steps
  ↓
Projection: Linear(2, d_model)
  ↓
Transformer Encoder (causal):
  - 1-2 layers
  - Pre-LN (LayerNorm → SelfAttention → residual)
  - Causal mask (no future)
  - d_model=64, n_heads=4, d_ff=128
  - Dropout 0.1
  ↓
Take last token: [:, -1, :]
  ↓
Head: Linear(d_model, 1) → r_{t+1}
```

## Data & features (same as Linear design)

- Single asset (SPY) to start.
- Window W=32; features per step: r (log-return), vol (10d rolling std).
- Standardize using train-window stats only; reuse for val/test.

## Splits (no leakage)

- Walk-forward: 70% train, 15% val, 15% test.
- Embargo K=5 days between splits to avoid overlap.

## Loss & optimization

- **Loss**: Huber (delta≈1e-3) for robustness to outliers.
- **Optimizer**: AdamW (lr=1e-3, wd=1e-2).
- **Gradient clipping**: 1.0 to prevent explosion.
- **Early stopping**: patience=10 on val loss.
- **Epochs**: max 200, typically stops earlier.

## Baselines

- Predict 0 return (constant).
- Predict last return r_{t-1} (momentum).
- Model must beat both on MAE.

## Anti-collapse checks

1. **Prediction std**: must be in [0.3, 1.5]×std(val returns). If ~0 → collapsed to mean. If >>1.5 → unstable.
2. **MAE vs baselines**: test_mae < baseline_mae.
3. **Hit-rate**: >50% over validation (within statistical noise).
4. **Attention pattern**: Inspect attention weights; if all mass on last token → trivial model.

## Pseudocode

```python
# 1. Data
r = diff(log(P)); vol = rolling_std(r, 10)
X = [r[t-W:t], vol[t-W:t]] for t in range(W, len(r))
y = r[t]
Split with embargo K=5; z-score by train stats.

# 2. Model
class TinyTransformer:
    proj = Linear(2, 64)
    encoder = TransformerEncoder(
        num_layers=1,
        d_model=64,
        n_heads=4,
        d_ff=128,
        dropout=0.1,
        pre_ln=True,
        causal=True
    )
    head = Linear(64, 1)
    
    forward(x):  # [B, W, 2]
        h = proj(x)  # [B, W, 64]
        h = encoder(h)  # [B, W, 64], causal mask
        return head(h[:, -1, :])  # [B, 1]

# 3. Train
AdamW(lr=1e-3, wd=1e-2), Huber(delta=1e-3), clip=1.0, early_stop(patience=10)

# 4. Validate
MAE < baseline; pred_std in [0.3, 1.5]×std(val_y); hit_rate > 50%
```

## If collapse detected

1. **Reduce capacity**: Use 1 layer, d_model=64, or fall back to Linear.
2. **Lower lr**: 5e-4 or 1e-4.
3. **Higher wd**: 5e-2.
4. **Increase dropout**: 0.2-0.3.
5. **Longer embargo**: K=10.
6. **Check attention**: If all weight on position 0 or -1, model is trivial.

## Why this won't collapse

- **Causal mask** prevents leakage.
- **1 layer + small d_model** limits memorization.
- **Pre-LN** stabilizes training.
- **Huber + weight decay + clip** regularize heavily.
- **Early stopping** prevents overfitting.
- **Embargo splits** ensure no test contamination.
- **Log-return targets** are stationary and bounded.

## Upgrade path (only after baseline works)

- Add 2nd layer (still keep d_model small).
- Relative positional bias instead of absolute PE.
- Multi-step prediction (predict r_{t+1:t+k}).
- Quantile heads (0.1/0.5/0.9) for distributional forecasts.
- Multi-asset panel with shared encoder.
