#!/usr/bin/env python3
"""Train minimal Transformer on cached CSV data."""
import argparse
import numpy as np
import torch
import torch.nn as nn
from lib.data import load_windows
from lib.data_ohlcv import load_windows_ohlcv
from model import TinyTransformer, LinearBaseline


def set_seed(seed=42):
    """Set all random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_loop(model, Xtr, ytr, Xva, yva, epochs=200, lr=1e-3, wd=1e-2, delta=1e-3, patience=10):
    """Train with Huber + AdamW + grad clip + early stopping."""
    Xtr_t = torch.tensor(Xtr, dtype=torch.float32)
    ytr_t = torch.tensor(ytr, dtype=torch.float32)
    Xva_t = torch.tensor(Xva, dtype=torch.float32)
    yva_t = torch.tensor(yva, dtype=torch.float32)
    
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    loss_fn = nn.HuberLoss(delta=delta)
    
    best_val_loss = float('inf')
    wait = 0
    best_state = None
    
    print(f"Epoch | Train Loss | Val Loss | Best Val | Patience")
    print("-" * 55)
    
    for epoch in range(epochs):
        # Train step
        model.train()
        opt.zero_grad()
        pred = model(Xtr_t)
        loss = loss_fn(pred, ytr_t)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        
        train_loss = loss.item()
        
        # Validation step
        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva_t), yva_t).item()
        
        # Log every 5 epochs or when new best
        is_best = val_loss < best_val_loss - 1e-9
        if epoch % 5 == 0 or is_best or epoch == epochs - 1:
            print(f"{epoch+1:5d} | {train_loss:10.6f} | {val_loss:8.6f} | {best_val_loss:8.6f} | {wait}/{patience}")
        
        # Early stopping
        if is_best:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print(f"\nEarly stopped at epoch {epoch+1}")
                break
    
    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)
    
    return model, best_val_loss


def evaluate(model, X, y):
    """Compute MAE, hit-rate, and prediction std."""
    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(X, dtype=torch.float32)).numpy()
    
    mae = float(np.mean(np.abs(pred - y)))
    hit_rate = float(np.mean(np.sign(pred) == np.sign(y)))
    pred_std = float(np.std(pred))
    
    return mae, hit_rate, pred_std, pred


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--csv', default='data/SPY.csv', help='Path to price CSV')
    p.add_argument('--ohlcv', action='store_true', help='Use OHLCV CSV with enhanced features')
    p.add_argument('--model', default='transformer', choices=['transformer', 'linear'], 
                   help='Model type')
    p.add_argument('--d_model', type=int, default=64, help='Transformer model dimension')
    p.add_argument('--n_heads', type=int, default=4, help='Number of attention heads')
    p.add_argument('--n_layers', type=int, default=1, help='Number of Transformer layers')
    p.add_argument('--d_ff', type=int, default=128, help='Feedforward dimension')
    p.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    p.add_argument('--W', type=int, default=32, help='Window size')
    p.add_argument('--embargo', type=int, default=5, help='Embargo days between splits')
    p.add_argument('--epochs', type=int, default=200, help='Max epochs')
    p.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    p.add_argument('--wd', type=float, default=1e-2, help='Weight decay')
    p.add_argument('--delta', type=float, default=1e-3, help='Huber delta')
    p.add_argument('--seed', type=int, default=42, help='Random seed')
    args = p.parse_args()
    
    set_seed(args.seed)
    
    # Load data
    print(f"Loading {args.csv}...")
    if args.ohlcv:
        Xtr, ytr, Xva, yva, Xte, yte, prev_val, prev_test = load_windows_ohlcv(
            args.csv, W=args.W, embargo=args.embargo
        )
    else:
        Xtr, ytr, Xva, yva, Xte, yte, prev_val, prev_test = load_windows(
            args.csv, W=args.W, embargo=args.embargo
        )
    print(f"Train: {len(ytr)}, Val: {len(yva)}, Test: {len(yte)}")
    print(f"Input shape: {Xtr.shape}")  # [samples, W, 2]
    
    # Build model
    input_dim = Xtr.shape[2]  # 2 for [r, vol]
    if args.model == 'transformer':
        model = TinyTransformer(
            input_dim=input_dim,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            d_ff=args.d_ff,
            dropout=args.dropout
        )
    else:
        model = LinearBaseline(input_dim=args.W * input_dim)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model}, params: {n_params}")
    
    # Train
    print(f"\nTraining for up to {args.epochs} epochs...")
    model, best_val_loss = train_loop(
        model, Xtr, ytr, Xva, yva,
        epochs=args.epochs, lr=args.lr, wd=args.wd, delta=args.delta
    )
    
    # Evaluate
    mae_val, hit_val, pred_std_val, pred_val = evaluate(model, Xva, yva)
    mae_test, hit_test, pred_std_test, pred_test = evaluate(model, Xte, yte)
    
    # Baselines
    mae_zero = float(np.mean(np.abs(yte)))
    mae_last = float(np.mean(np.abs(prev_test - yte)))
    hit_last = float(np.mean(np.sign(prev_test) == np.sign(yte)))
    
    # Collapse checks
    val_y_std = float(np.std(yva))
    collapse_ok = (0.3 * val_y_std <= pred_std_val <= 1.5 * val_y_std)
    
    # Report
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print(f"Best val loss: {best_val_loss:.6f}")
    print(f"\nValidation:")
    print(f"  MAE: {mae_val:.6f}")
    print(f"  Hit-rate: {hit_val:.3f}")
    print(f"  Pred std: {pred_std_val:.6f}")
    print(f"  Target std: {val_y_std:.6f}")
    print(f"\nTest:")
    print(f"  MAE: {mae_test:.6f}")
    print(f"  Hit-rate: {hit_test:.3f}")
    print(f"  Pred std: {pred_std_test:.6f}")
    print(f"\nBaselines:")
    print(f"  Predict-zero MAE: {mae_zero:.6f}")
    print(f"  Predict-last MAE: {mae_last:.6f}, Hit: {hit_last:.3f}")
    print(f"\nCollapse check: {'✓ PASS' if collapse_ok else '✗ FAIL'}")
    print(f"  (pred_std should be in [{0.3*val_y_std:.6f}, {1.5*val_y_std:.6f}])")
    
    # Warnings
    print("\n" + "="*60)
    if mae_test > mae_zero:
        print("⚠️  Model worse than baseline-zero!")
        print("   → Try: lower --lr (5e-4), higher --wd (5e-2), or --model linear")
    if mae_test > mae_last:
        print("⚠️  Model worse than baseline-last (momentum)!")
    if not collapse_ok:
        if pred_std_val < 0.3 * val_y_std:
            print("⚠️  Predictions collapsing to mean (std too low)!")
            print("   → Try: lower --wd, higher --lr, or --model linear")
        else:
            print("⚠️  Predictions unstable (std too high)!")
            print("   → Try: lower --lr, higher --wd, increase --dropout")
    if hit_test < 0.48:
        print("⚠️  Hit-rate below 50% (no directional signal).")
    
    if collapse_ok and mae_test < mae_zero and mae_test < mae_last:
        print("✓ Model looks good! Beats baselines and passes collapse check.")
    print("="*60)


if __name__ == '__main__':
    main()
