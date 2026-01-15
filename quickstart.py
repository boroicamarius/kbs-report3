#!/usr/bin/env python3
"""
Quick Start Guide - Run this to test the entire pipeline
"""

import sys
import os
import pandas as pd
import numpy as np

# Add project to path
sys.path.insert(0, '/Users/boroicamarius/Development/kbs-report3')

def main():
    print("=" * 80)
    print("BOUNDARY PREDICTION FOR TRADING - QUICK START")
    print("=" * 80)
    
    print("\n[Step 1] Testing imports...")
    try:
        import torch
        import pandas as pd
        import numpy as np
        from data.binance_loader import BinanceDataLoader, FeatureEngineer
        from models.hybrid_model import DualHeadHybrid
        from configs.config import config
        from utils.helpers import get_device, count_parameters
        print("✓ All imports successful")
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        print("Please run: pip install -r requirements.txt")
        return False
    
    print("\n[Step 2] Testing device setup...")
    try:
        device = get_device('cuda')
        print(f"✓ Device: {device}")
    except Exception as e:
        print(f"✗ Device setup failed: {e}")
        return False
    
    print("\n[Step 3] Creating synthetic data...")
    try:
        df = create_synthetic_ohlcv(100)
        print(f"✓ Created {len(df)} OHLCV candles")
        print(f"  Shape: {df.shape}")
    except Exception as e:
        print(f"✗ Data creation failed: {e}")
        return False
    
    print("\n[Step 4] Feature engineering...")
    try:
        from data.binance_loader import DataPreprocessor
        X, y_high, y_low = DataPreprocessor.preprocess_pipeline(df, lookback=60, horizon=12)
        print(f"✓ Features prepared")
        print(f"  X shape: {X.shape}")
        print(f"  Targets shape: y_high {y_high.shape}, y_low {y_low.shape}")
    except Exception as e:
        print(f"✗ Feature engineering failed: {e}")
        return False
    
    print("\n[Step 5] Building model...")
    try:
        model = DualHeadHybrid(
            input_dim=X.shape[2],
            hidden_dim=128,
            cnn_filters=[64, 128],
            lstm_layers=2,
            dropout=0.2
        ).to(device)
        params = count_parameters(model)
        print(f"✓ Model built successfully")
        print(f"  Parameters: {params:,}")
    except Exception as e:
        print(f"✗ Model building failed: {e}")
        return False
    
    print("\n[Step 6] Test forward pass...")
    try:
        import torch
        X_test = torch.FloatTensor(X[:2]).to(device)  # 2 samples
        pred_high, pred_low, attn = model(X_test)
        print(f"✓ Forward pass successful")
        print(f"  Output shapes: pred_high {pred_high.shape}, pred_low {pred_low.shape}")
        print(f"  Attention shape: {attn.shape}")
    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        return False
    
    print("\n[Step 7] Testing loss function...")
    try:
        from training.loss_functions import HybridBoundaryLoss
        loss_fn = HybridBoundaryLoss(gamma=0.6)
        y_high_batch = torch.FloatTensor([[55000.0], [56000.0]]).to(device)
        y_low_batch = torch.FloatTensor([[50000.0], [51000.0]]).to(device)
        loss = loss_fn(pred_high, y_high_batch, pred_low, y_low_batch)
        print(f"✓ Loss computation successful")
        print(f"  Loss value: {loss.item():.6f}")
    except Exception as e:
        print(f"✗ Loss function failed: {e}")
        return False
    
    print("\n[Step 8] Testing evaluation metrics...")
    try:
        from evaluation.metrics import BoundaryMetrics
        pred_high_np = pred_high.detach().cpu().numpy().flatten()
        pred_low_np = pred_low.detach().cpu().numpy().flatten()
        actual_high = y_high[-2:]
        actual_low = y_low[-2:]
        
        bc = BoundaryMetrics.boundary_coverage(pred_high_np, pred_low_np, actual_high, actual_low)
        print(f"✓ Metrics computation successful")
        print(f"  Boundary Coverage: {bc*100:.1f}%")
    except Exception as e:
        print(f"✗ Metrics failed: {e}")
        return False
    
    print("\n[Step 9] Testing backtesting engine...")
    try:
        from evaluation.backtest import BacktestEngine
        prices = df['close'].values[-20:]
        pred_high_bt = prices.max() * 1.01  # Simplistic prediction
        pred_low_bt = prices.min() * 0.99
        
        engine = BacktestEngine()
        results = engine.backtest(prices, 
                                  np.ones_like(prices) * pred_high_bt,
                                  np.ones_like(prices) * pred_low_bt)
        print(f"✓ Backtest engine successful")
        print(f"  Trades executed: {results['num_trades']}")
        print(f"  Return: {results['total_return_pct']:.2f}%")
    except Exception as e:
        print(f"✗ Backtest failed: {e}")
        return False
    
    print("\n" + "=" * 80)
    print("✓ ALL TESTS PASSED!")
    print("=" * 80)
    print("\nNext steps:")
    print("1. Run the full pipeline: python main.py")
    print("2. Open Jupyter notebook: jupyter notebook notebooks/01_EDA.ipynb")
    print("3. Check results: cat logs/results.json")
    print("4. Read documentation: README.md")
    
    return True


def create_synthetic_ohlcv(n_samples: int = 100) -> pd.DataFrame:
    """Create synthetic OHLCV data for testing."""
    
    np.random.seed(42)
    returns = np.random.normal(0.0001, 0.02, n_samples)
    prices = 50000 * np.cumprod(1 + returns)
    
    data = []
    for i in range(n_samples):
        close = prices[i]
        open_price = close * (1 + np.random.normal(0, 0.005))
        high = max(open_price, close) * (1 + abs(np.random.normal(0, 0.01)))
        low = min(open_price, close) * (1 - abs(np.random.normal(0, 0.01)))
        volume = np.random.uniform(100, 1000)
        
        data.append({
            'timestamp': pd.Timestamp('2024-01-01') + pd.Timedelta(hours=i),
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })
    
    return pd.DataFrame(data)


if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
