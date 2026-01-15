"""
Main entry point for training and evaluating the boundary prediction model.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from pathlib import Path
import json
from datetime import datetime

# Import modules
from data.binance_loader import BinanceDataLoader, FeatureEngineer, DataPreprocessor
from data.custom_dataset import BoundaryPredictionDataset, DataSplitter
from models.hybrid_model import DualHeadHybrid
from models.baselines import ATRBaseline, VanillaLSTM
from training.loss_functions import HybridBoundaryLoss, ScalarRegressionLoss
from training.trainer import Trainer, get_predictions
from evaluation.metrics import BoundaryMetrics
from evaluation.backtest import BacktestEngine, BuyHoldBaseline
from evaluation.walk_forward import WalkForwardValidator
from configs.config import config
from utils.helpers import set_seed, get_device, count_parameters, format_results, create_directories


def lazy_load_data(max_samples: int = 5000) -> pd.DataFrame:
    """Lazy load data in chunks to prevent memory overflow."""
    data_loader = BinanceDataLoader(data_dir='./data/raw')
    data_path = Path('./data/raw') / f"{config['data']['symbol'].replace('/', '_')}_{config['data']['interval']}.csv"
    
    try:
        if data_path.exists():
            print(f"Lazy loading data from {data_path}...")
            # Load only the last max_samples rows to save memory
            with open(data_path, 'r') as f:
                line_count = sum(1 for _ in f) - 1  # exclude header
            
            skiprows = max(0, line_count - max_samples)
            df = pd.read_csv(data_path, skiprows=range(1, skiprows + 1) if skiprows > 0 else None)
            print(f"Loaded last {min(len(df), max_samples)} samples (skipped {skiprows} older samples)")
        else:
            print(f"Fetching data from Binance (lazy loading last {max_samples} candles)...")
            df = data_loader.fetch_binance_data(
                symbol=config['data']['symbol'],
                interval=config['data']['interval'],
                start_date=config['data']['start_date'],
                end_date=config['data']['end_date']
            )
            # Keep only last max_samples
            if len(df) > max_samples:
                df = df.iloc[-max_samples:].reset_index(drop=True)
                print(f"Limited to last {max_samples} samples")
    except Exception as e:
        print(f"Warning: Could not fetch data: {e}")
        print(f"Creating synthetic data for demonstration ({max_samples} samples)...")
        df = create_synthetic_data(max_samples)
    
    return df


def main():
    """Main training and evaluation pipeline."""
    
    # Setup
    set_seed(config['seed'])
    device = get_device(config['device'])
    create_directories([config['checkpoint_dir'], config['log_dir']])
    
    print("=" * 80)
    print("Boundary Prediction for Algorithmic Trading")
    print("=" * 80)
    
    # ==================== Load Data ====================
    print("\n[1] Loading data (lazy load - memory efficient)...")
    
    max_samples = 5000  # Load only last 5000 samples (~200 hours of data)
    df = lazy_load_data(max_samples=max_samples)
    
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    # ==================== Feature Engineering ====================
    print("\n[2] Feature engineering (this may take a minute)...")
    try:
        X, y_high, y_low = DataPreprocessor.preprocess_pipeline(
            df,
            lookback=config['data']['lookback'],
            horizon=config['data']['horizon']
        )
        print(f"Features shape: {X.shape}, Targets shape: {y_high.shape}")
    except MemoryError:
        print("Memory overflow during feature engineering. Reducing data size...")
        df = df.iloc[-2000:].reset_index(drop=True)  # Use only last 2000 samples
        X, y_high, y_low = DataPreprocessor.preprocess_pipeline(
            df,
            lookback=config['data']['lookback'],
            horizon=config['data']['horizon']
        )
        print(f"Features shape after reduction: {X.shape}, Targets shape: {y_high.shape}")
    
    # ==================== Data Splitting ====================
    print("\n[3] Splitting data (temporal split - no look-ahead bias)...")
    
    # Skip if too few samples
    if len(X) < 10:
        print(f"Warning: Only {len(X)} samples. Skipping training.")
        print("Try using more data or reducing the lookback/horizon parameters.")
        return
    
    splits = DataSplitter.temporal_split(
        X, y_high, y_low,
        train_ratio=config['split']['train_ratio'],
        val_ratio=config['split']['val_ratio']
    )
    
    print(f"Train size: {len(splits['train']['X'])}")
    print(f"Val size: {len(splits['val']['X'])}")
    print(f"Test size: {len(splits['test']['X'])}")
    
    # ==================== Create Datasets ====================
    print("\n[4] Creating PyTorch datasets...")
    
    train_dataset = BoundaryPredictionDataset(
        splits['train']['X'], splits['train']['y_high'], splits['train']['y_low'],
        normalize_targets=False
    )
    val_dataset = BoundaryPredictionDataset(
        splits['val']['X'], splits['val']['y_high'], splits['val']['y_low'],
        normalize_targets=False
    )
    test_dataset = BoundaryPredictionDataset(
        splits['test']['X'], splits['test']['y_high'], splits['test']['y_low'],
        normalize_targets=False
    )
    
    train_loader = DataLoader(train_dataset, batch_size=config['training']['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config['training']['batch_size'], shuffle=False)
    
    print(f"✓ Train batches: {len(train_loader)}")
    print(f"✓ Val batches: {len(val_loader)}")
    print(f"✓ Test batches: {len(test_loader)}")
    
    # ==================== Build Model ====================
    print("\n[5] Building model...")
    
    model = DualHeadHybrid(
        input_dim=config['model']['input_dim'],
        hidden_dim=config['model']['hidden_dim'],
        cnn_filters=config['model']['cnn_filters'],
        lstm_layers=config['model']['lstm_layers'],
        dropout=config['model']['dropout']
    ).to(device)
    
    params = count_parameters(model)
    print(f"✓ Model Parameters: {params:,}")
    print(f"✓ Device: {device}")
    print(f"✓ Learning Rate: {config['training']['learning_rate']}")
    print(f"✓ Batch Size: {config['training']['batch_size']}")
    print(f"✓ Loss Type: Hybrid (gamma={config['loss']['gamma']}, penalty={config['loss']['penalty_weight']})")
    
    # ==================== Setup Training ====================
    print("\n[6] Setting up training...")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=config['training']['learning_rate'],
                                 weight_decay=config['training']['weight_decay'])
    
    loss_fn = HybridBoundaryLoss(
        gamma=config['loss']['gamma'],
        penalty_weight=config['loss']['penalty_weight'],
        tau_high=config['loss']['tau_high'],
        tau_low=config['loss']['tau_low']
    ).to(device)
    
    print(f"✓ Optimizer: Adam")
    print(f"✓ Loss Function: HybridBoundaryLoss")
    print(f"✓ Max Epochs: {config['training']['epochs']}")
    print(f"✓ Early Stopping Patience: {config['training']['early_stopping_patience']}")
    
    trainer = Trainer(model, optimizer, loss_fn, device=device,
                     checkpoint_dir=config['checkpoint_dir'])
    
    # ==================== Train Model ====================
    print("\n[7] Training model...")
    print(f"⏱  Starting training at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-" * 80)
    
    fit_results = trainer.fit(
        train_loader, val_loader,
        epochs=config['training']['epochs'],
        early_stopping_patience=config['training']['early_stopping_patience'],
        verbose=True  # Force verbose output
    )
    
    print("-" * 80)
    print(f"\n✓ Training complete!")
    print(f"✓ Best epoch: {fit_results['best_epoch']}")
    print(f"✓ Best validation loss: {fit_results['best_val_loss']:.6f}")
    print(f"✓ Training finished at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Load best model
    best_checkpoint = Path(config['checkpoint_dir']) / 'best_model.pt'
    if best_checkpoint.exists():
        trainer.load_checkpoint(str(best_checkpoint))
        print(f"Loaded best model from {best_checkpoint}")
    
    # ==================== Evaluate ====================
    print("\n[8] Evaluating on test set...")
    
    pred_high, pred_low, attn = get_predictions(model, test_loader, device)
    
    print(f"✓ Predictions generated")
    print(f"  - High predictions shape: {pred_high.shape}")
    print(f"  - Low predictions shape: {pred_low.shape}")
    print(f"  - Attention weights shape: {attn.shape}")
    
    metrics = BoundaryMetrics.compute_all_metrics(
        pred_high, pred_low,
        test_dataset.y_high_original, test_dataset.y_low_original
    )
    
    print(f"\nTest Set Metrics:")
    print(f"  - Boundary Coverage: {metrics['boundary_coverage']:.2%}")
    print(f"  - Width Efficiency: {metrics['width_efficiency']:.4f}")
    print(f"  - Winkler Score: {metrics['winkler_score']:.4f}")
    print(f"  - MAE (High): {metrics['mae_high']:.6f}")
    print(f"  - MAE (Low): {metrics['mae_low']:.6f}")
    print(f"  - RMSE (High): {metrics['rmse_high']:.6f}")
    print(f"  - RMSE (Low): {metrics['rmse_low']:.6f}")
    
    print("\nTest Metrics:")
    print(format_results(metrics))
    
    # ==================== Backtesting ====================
    print("\n[9] Backtesting trading strategy...")
    
    # Get test prices
    test_df = df.iloc[-len(pred_high):].reset_index(drop=True)
    test_close = test_df['close'].values
    
    # Strategy backtest
    bt_engine = BacktestEngine(
        initial_capital=config['backtest']['initial_capital'],
        position_size=config['backtest']['position_size'],
        slippage=config['backtest']['slippage']
    )
    
    bt_results = bt_engine.backtest(test_close, pred_high, pred_low)
    
    print(f"\nStrategy Results:")
    print(f"Number of Trades: {bt_results['num_trades']}")
    print(f"Win Rate: {bt_results['win_rate']*100:.2f}%")
    print(f"Total Return: {bt_results['total_return_pct']:.2f}%")
    print(f"Sharpe Ratio: {bt_results['sharpe_ratio']:.4f}")
    print(f"Max Drawdown: {bt_results['max_drawdown']*100:.2f}%")
    print(f"Final Capital: ${bt_results['final_capital']:,.2f}")
    
    # Buy & Hold comparison
    bh_results = BuyHoldBaseline.backtest(test_close, config['backtest']['initial_capital'])
    
    print(f"\nBuy & Hold Results:")
    print(f"Total Return: {bh_results['total_return_pct']:.2f}%")
    print(f"Sharpe Ratio: {bh_results['sharpe_ratio']:.4f}")
    print(f"Max Drawdown: {bh_results['max_drawdown']*100:.2f}%")
    
    # ==================== Save Results ====================
    print("\n[10] Saving results...")
    
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'training': fit_results,
        'test_metrics': metrics,
        'backtest_results': {
            'strategy': bt_results,
            'buy_hold': bh_results
        }
    }
    
    results_path = Path(config['log_dir']) / 'results.json'
    with open(results_path, 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    print(f"Results saved to {results_path}")
    
    print("\n" + "=" * 80)
    print("Training and evaluation complete!")
    print("=" * 80)


def create_synthetic_data(n_samples: int, initial_price: float = 50000.0) -> pd.DataFrame:
    """
    Create synthetic OHLCV data for testing.
    
    Args:
        n_samples: Number of samples
        initial_price: Starting price
    
    Returns:
        DataFrame with synthetic OHLCV data
    """
    np.random.seed(42)
    
    # Generate random walk
    returns = np.random.normal(0.0001, 0.02, n_samples)
    prices = initial_price * np.cumprod(1 + returns)
    
    # Create OHLCV
    data = []
    for i in range(n_samples):
        close = prices[i]
        open_price = close * (1 + np.random.normal(0, 0.005))
        high = max(open_price, close) * (1 + abs(np.random.normal(0, 0.01)))
        low = min(open_price, close) * (1 - abs(np.random.normal(0, 0.01)))
        volume = np.random.uniform(100, 1000)
        
        data.append({
            'timestamp': pd.Timestamp.now() + pd.Timedelta(hours=i),
            'open': open_price,
            'high': high,
            'low': low,
            'close': close,
            'volume': volume
        })
    
    return pd.DataFrame(data)


if __name__ == '__main__':
    main()
