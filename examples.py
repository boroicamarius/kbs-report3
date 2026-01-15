"""
Example Usage Guide - Shows how to use the boundary prediction system
"""

# ============================================================================
# EXAMPLE 1: Basic Training Pipeline
# ============================================================================

def example_basic_training():
    """
    Simple example: Load data, train model, evaluate
    """
    import torch
    import numpy as np
    from data.binance_loader import BinanceDataLoader, DataPreprocessor
    from data.custom_dataset import BoundaryPredictionDataset, DataSplitter
    from models.hybrid_model import DualHeadHybrid
    from training.loss_functions import HybridBoundaryLoss
    from training.trainer import Trainer
    from torch.utils.data import DataLoader
    
    # 1. Create synthetic data
    print("1. Creating data...")
    def create_data():
        import pandas as pd
        np.random.seed(42)
        prices = 50000 * np.cumprod(1 + np.random.normal(0.0001, 0.02, 500))
        data = pd.DataFrame({
            'timestamp': pd.date_range('2024-01-01', periods=500, freq='h'),
            'open': prices,
            'high': prices * 1.01,
            'low': prices * 0.99,
            'close': prices,
            'volume': np.random.uniform(100, 1000, 500)
        })
        return data
    
    df = create_data()
    
    # 2. Preprocess
    print("2. Preprocessing...")
    X, y_high, y_low = DataPreprocessor.preprocess_pipeline(df, lookback=60, horizon=12)
    
    # 3. Split
    print("3. Splitting data...")
    splits = DataSplitter.temporal_split(X, y_high, y_low, train_ratio=0.6, val_ratio=0.2)
    
    # 4. Create datasets
    train_dataset = BoundaryPredictionDataset(
        splits['train']['X'], splits['train']['y_high'], splits['train']['y_low']
    )
    val_dataset = BoundaryPredictionDataset(
        splits['val']['X'], splits['val']['y_high'], splits['val']['y_low']
    )
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    
    # 5. Build model
    print("4. Building model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DualHeadHybrid(input_dim=X.shape[2], hidden_dim=64).to(device)
    
    # 6. Setup training
    print("5. Setting up training...")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = HybridBoundaryLoss(gamma=0.6).to(device)
    trainer = Trainer(model, optimizer, loss_fn, device=device)
    
    # 7. Train
    print("6. Training (10 epochs)...")
    results = trainer.fit(train_loader, val_loader, epochs=10, 
                         early_stopping_patience=5, verbose=True)
    
    print(f"\nTraining complete! Best loss: {results['best_val_loss']:.6f}")
    return model, trainer


# ============================================================================
# EXAMPLE 2: Evaluate with Custom Metrics
# ============================================================================

def example_evaluation():
    """
    Example: Evaluate predictions with boundary metrics
    """
    import torch
    import numpy as np
    from evaluation.metrics import BoundaryMetrics
    
    # Dummy predictions
    pred_high = np.array([55000, 56000, 57000, 58000])
    pred_low = np.array([49000, 50000, 51000, 52000])
    
    # Dummy actuals (with some violations)
    actual_high = np.array([54500, 56500, 57200, 58500])
    actual_low = np.array([49500, 50500, 50800, 52500])
    
    # Compute metrics
    print("Computing boundary metrics...")
    metrics = BoundaryMetrics.compute_all_metrics(
        pred_high, pred_low, actual_high, actual_low
    )
    
    print("\nBoundary Metrics:")
    for metric_name, value in metrics.items():
        if isinstance(value, float):
            if 'coverage' in metric_name or 'efficiency' in metric_name:
                print(f"  {metric_name:25s}: {value:8.2%}")
            else:
                print(f"  {metric_name:25s}: {value:12.4f}")
    
    return metrics


# ============================================================================
# EXAMPLE 3: Backtesting Strategy
# ============================================================================

def example_backtesting():
    """
    Example: Run backtest with predicted boundaries
    """
    import numpy as np
    from evaluation.backtest import BacktestEngine, BuyHoldBaseline
    
    # Dummy price series
    prices = np.array([50000, 50100, 50200, 50500, 51000, 50800, 51200, 51500, 51300, 50900])
    
    # Generate predictions
    pred_high = prices * 1.02  # 2% above current
    pred_low = prices * 0.98   # 2% below current
    
    # Run backtest
    print("Running backtest...")
    engine = BacktestEngine(initial_capital=100000, position_size=0.1)
    results = engine.backtest(prices, pred_high, pred_low)
    
    print("\nBacktest Results:")
    print(f"  Trades: {results['num_trades']}")
    print(f"  Win Rate: {results['win_rate']*100:.1f}%")
    print(f"  Return: {results['total_return_pct']:.2f}%")
    print(f"  Sharpe: {results['sharpe_ratio']:.2f}")
    print(f"  Max DD: {results['max_drawdown']*100:.1f}%")
    
    # Compare with buy & hold
    print("\nBuy & Hold Comparison:")
    bh = BuyHoldBaseline.backtest(prices)
    print(f"  Return: {bh['total_return_pct']:.2f}%")
    print(f"  Max DD: {bh['max_drawdown']*100:.1f}%")
    
    return results


# ============================================================================
# EXAMPLE 4: Using Different Data Sources
# ============================================================================

def example_custom_data():
    """
    Example: Use custom data source instead of Binance
    """
    import pandas as pd
    import numpy as np
    from data.binance_loader import DataPreprocessor
    
    # Load from CSV
    print("Loading data from CSV...")
    df = pd.read_csv('my_ohlcv_data.csv', parse_dates=['timestamp'])
    
    # Or generate synthetic
    print("Generating synthetic data...")
    np.random.seed(42)
    n = 1000
    prices = 100 * np.cumprod(1 + np.random.normal(0, 0.01, n))
    df = pd.DataFrame({
        'timestamp': pd.date_range('2024-01-01', periods=n, freq='h'),
        'open': prices,
        'high': prices * np.random.uniform(1.0, 1.02, n),
        'low': prices * np.random.uniform(0.98, 1.0, n),
        'close': prices,
        'volume': np.random.uniform(100, 1000, n)
    })
    
    print(f"Data shape: {df.shape}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    # Preprocess
    X, y_high, y_low = DataPreprocessor.preprocess_pipeline(df)
    print(f"Preprocessed shapes: X {X.shape}, y_high {y_high.shape}, y_low {y_low.shape}")


# ============================================================================
# EXAMPLE 5: Walk-Forward Validation
# ============================================================================

def example_walk_forward_validation():
    """
    Example: Implement Walk-Forward Validation for robust backtesting
    """
    from evaluation.walk_forward import WalkForwardValidator
    import numpy as np
    
    # Setup
    n_samples = 1000
    validator = WalkForwardValidator(
        data_length=n_samples,
        initial_train_size=600,
        test_size=100,
        step_size=50
    )
    
    # Get windows
    windows = validator.get_windows()
    print(f"Walk-Forward Validation: {len(windows)} folds\n")
    
    for i, window in enumerate(windows[:3]):  # Show first 3
        print(f"Fold {window.fold + 1}:")
        print(f"  Train: [{window.train_start:4d}, {window.train_end:4d}]")
        print(f"  Test:  [{window.test_start:4d}, {window.test_end:4d}]")
        print(f"  Train size: {window.train_end - window.train_start}")
        print(f"  Test size: {window.test_end - window.test_start}\n")


# ============================================================================
# EXAMPLE 6: Attention Visualization
# ============================================================================

def example_attention_visualization():
    """
    Example: Visualize learned attention weights
    """
    import torch
    import numpy as np
    import matplotlib.pyplot as plt
    from models.hybrid_model import DualHeadHybrid
    
    # Create dummy input
    batch_size = 1
    lookback = 60
    input_dim = 14
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = DualHeadHybrid(input_dim=input_dim).to(device)
    
    X = torch.randn(batch_size, lookback, input_dim).to(device)
    
    # Forward pass
    with torch.no_grad():
        pred_high, pred_low, attn_weights = model(X)
    
    attn = attn_weights[0].cpu().numpy()
    
    # Visualize
    print("Visualizing attention weights...")
    plt.figure(figsize=(12, 4))
    plt.plot(attn)
    plt.xlabel('Time Step (Hours Ago)')
    plt.ylabel('Attention Weight')
    plt.title('Learned Temporal Attention Pattern')
    plt.grid(True, alpha=0.3)
    
    print(f"Max attention at step: {np.argmax(attn)}")
    print(f"Top 5 important steps: {np.argsort(attn)[-5:][::-1]}")
    
    plt.show()


# ============================================================================
# EXAMPLE 7: Hyperparameter Tuning with Optuna (Template)
# ============================================================================

def example_hyperparameter_tuning():
    """
    Example: Tune hyperparameters with Optuna
    """
    try:
        import optuna
    except ImportError:
        print("Optuna not installed. Run: pip install optuna")
        return
    
    print("Hyperparameter tuning setup...")
    
    def objective(trial):
        """Objective function for Optuna."""
        # Suggest hyperparameters
        lr = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
        hidden_dim = trial.suggest_categorical('hidden_dim', [64, 128, 256])
        dropout = trial.suggest_float('dropout', 0.1, 0.5)
        gamma = trial.suggest_float('gamma', 0.1, 0.9)
        
        # Create and train model (simplified)
        # In real usage, train a full model and return validation loss
        
        # For demo, return random loss
        import numpy as np
        loss = np.random.random() * 100
        
        return loss
    
    # Create study
    study = optuna.create_study(direction='minimize')
    
    # Optimize (limited trials for demo)
    print("Running 5 trial optimization (for demo)...")
    study.optimize(objective, n_trials=5, show_progress_bar=True)
    
    # Get results
    print(f"\nBest trial: {study.best_trial.number}")
    print(f"Best params: {study.best_params}")
    print(f"Best loss: {study.best_value:.6f}")


# ============================================================================
# MAIN - Run examples
# ============================================================================

if __name__ == '__main__':
    import sys
    
    examples = {
        '1': ('Basic Training', example_basic_training),
        '2': ('Evaluation Metrics', example_evaluation),
        '3': ('Backtesting', example_backtesting),
        '4': ('Custom Data', example_custom_data),
        '5': ('Walk-Forward Validation', example_walk_forward_validation),
        '6': ('Attention Visualization', example_attention_visualization),
        '7': ('Hyperparameter Tuning', example_hyperparameter_tuning),
    }
    
    print("=" * 70)
    print("BOUNDARY PREDICTION - USAGE EXAMPLES")
    print("=" * 70)
    print("\nAvailable examples:")
    
    for key, (name, _) in examples.items():
        print(f"  {key}. {name}")
    
    print("\n  0. Run all examples")
    print("  q. Quit")
    
    choice = input("\nSelect example (0-7): ").strip()
    
    if choice == '0':
        for key, (name, func) in examples.items():
            print(f"\n{'=' * 70}")
            print(f"EXAMPLE {key}: {name}")
            print('=' * 70)
            try:
                func()
            except Exception as e:
                print(f"Error: {e}")
    elif choice in examples:
        name, func = examples[choice]
        print(f"\n{'=' * 70}")
        print(f"EXAMPLE: {name}")
        print('=' * 70)
        try:
            func()
        except Exception as e:
            print(f"Error: {e}")
            print(f"\nNote: Some examples require specific data or dependencies.")
    elif choice != 'q':
        print("Invalid choice.")
