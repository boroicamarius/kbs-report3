"""
Configuration file for boundary prediction model.
"""

config = {
    # Data Configuration
    'data': {
        'symbol': 'BTC/USDT',
        'interval': '1h',
        'start_date': '2020-01-01',
        'end_date': '2024-12-31',
        'lookback': 60,  # 2.5 days
        'horizon': 12,   # 12 hours
    },
    
    # Model Configuration
    'model': {
        'input_dim': 14,  # Number of features
        'hidden_dim': 128,
        'cnn_filters': [64, 128],
        'lstm_layers': 2,
        'dropout': 0.2,
        'bidirectional': True,
    },
    
    # Loss Configuration
    'loss': {
        'loss_type': 'hybrid',  # 'umse', 'pinball', or 'hybrid'
        'gamma': 0.6,  # Weight for UMSE vs Pinball
        'penalty_weight': 4.0,  # UMSE penalty for breaches
        'safe_weight': 0.1,  # UMSE weight for safe predictions
        'tau_high': 0.90,  # Quantile for high boundary
        'tau_low': 0.10,   # Quantile for low boundary
    },
    
    # Training Configuration
    'training': {
        'batch_size': 32,
        'learning_rate': 1e-3,
        'epochs': 100,
        'early_stopping_patience': 20,
        'weight_decay': 1e-5,
        'optimizer': 'adam',  # 'adam', 'sgd', 'adamw'
        'scheduler': 'cosine',  # 'cosine', 'step', 'exponential'
    },
    
    # Data Split Configuration
    'split': {
        'train_ratio': 0.6,
        'val_ratio': 0.2,
        'test_ratio': 0.2,
    },
    
    # Walk-Forward Validation Configuration
    'wfv': {
        'enabled': True,
        'initial_train_size': 500,  # Initial training window (days)
        'test_size': 100,  # Test window size (days)
        'step_size': 50,  # How far to slide forward
    },
    
    # Backtesting Configuration
    'backtest': {
        'initial_capital': 100000.0,
        'position_size': 0.1,  # 10% of capital per trade
        'slippage': 0.0001,  # 0.01% slippage
    },
    
    # Logging & Checkpointing
    'checkpoint_dir': './checkpoints',
    'log_dir': './logs',
    'device': 'cuda',  # 'cuda' or 'cpu'
    'seed': 42,
    'verbose': True,
}
