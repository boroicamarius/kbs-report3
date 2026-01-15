# Architectural Design Document

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                   BOUNDARY PREDICTION SYSTEM                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐             │
│  │   DATA I/O   │   │  PREPROCESSING │   │  FEATURE ENG │             │
│  │              │───│               │───│              │             │
│  │ • CCXT       │   │ • Scaling     │   │ • Indicators │             │
│  │ • CSV        │   │ • Normalization  │ • Momentum   │             │
│  │ • Synthetic  │   │ • Windows     │   │ • Volume     │             │
│  └──────────────┘   └──────────────┘   └──────────────┘             │
│                            ↓                                         │
│                    ┌───────────────┐                                │
│                    │  SEQUENCES    │                                │
│                    │ (60, 14)      │                                │
│                    └───────────────┘                                │
│                            ↓                                         │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │             NEURAL NETWORK ARCHITECTURE                    │   │
│  ├─────────────────────────────────────────────────────────────┤   │
│  │                                                             │   │
│  │  Input: (Batch, 60, 14)                                    │   │
│  │     ↓                                                       │   │
│  │  ┌─────────────────────────────────────┐                   │   │
│  │  │ CNN FEATURE EXTRACTOR               │                   │   │
│  │  │ • Conv1d(14→64, kernel=3)          │                   │   │
│  │  │ • Conv1d(64→128, kernel=3)         │                   │   │
│  │  │ • ReLU + BatchNorm + Dropout       │                   │   │
│  │  │ Output: (Batch, 60, 128)           │                   │   │
│  │  └─────────────────────────────────────┘                   │   │
│  │     ↓                                                       │   │
│  │  ┌─────────────────────────────────────┐                   │   │
│  │  │ BILSTM TEMPORAL PROCESSOR           │                   │   │
│  │  │ • BiLSTM(128→256, layers=2)        │                   │   │
│  │  │ • Forward + Backward pass           │                   │   │
│  │  │ Output: (Batch, 60, 256)           │                   │   │
│  │  └─────────────────────────────────────┘                   │   │
│  │     ↓                                                       │   │
│  │  ┌─────────────────────────────────────┐                   │   │
│  │  │ TEMPORAL ATTENTION MECHANISM        │                   │   │
│  │  │ • Softmax(Linear(256→1))           │                   │   │
│  │  │ • Weighted sum of all timesteps    │                   │   │
│  │  │ • Output: (Batch, 256)              │                   │   │
│  │  │ • Attention weights: (Batch, 60)   │                   │   │
│  │  └─────────────────────────────────────┘                   │   │
│  │     ↓                                                       │   │
│  │  ┌──────────────────┬──────────────────┐                   │   │
│  │  │  HIGH HEAD       │   LOW HEAD       │                   │   │
│  │  │ (Take-Profit)    │  (Stop-Loss)     │                   │   │
│  │  │                  │                  │                   │   │
│  │  │ Dense(256→128)   │ Dense(256→128)   │                   │   │
│  │  │ ReLU + Dropout   │ ReLU + Dropout   │                   │   │
│  │  │ Dense(128→1)     │ Dense(128→1)     │                   │   │
│  │  │                  │                  │                   │   │
│  │  │ Output: pred_high│ Output: pred_low │                   │   │
│  │  └──────────────────┴──────────────────┘                   │   │
│  │                                                             │   │
│  └─────────────────────────────────────────────────────────────┘   │
│            ↙         ↓         ↖                                    │
│      ┌─────────┐ ┌───────┐ ┌─────────┐                              │
│      │ TRAINING│ │ LOSS  │ │BACKTEST │                              │
│      │         │ │       │ │         │                              │
│      │ • Adam  │ │UMSE + │ │ Trading │                              │
│      │ • Early │ │Pinball│ │Simulator│                              │
│      │   Stop  │ │Hybrid │ │         │                              │
│      └─────────┘ └───────┘ └─────────┘                              │
│            ↓         ↓         ↓                                     │
│      ┌────────────────────────────────┐                             │
│      │  EVALUATION & METRICS          │                             │
│      │  • Boundary Coverage           │                             │
│      │  • Width Efficiency            │                             │
│      │  • Winkler Score               │                             │
│      │  • Sharpe Ratio                │                             │
│      │  • Max Drawdown                │                             │
│      └────────────────────────────────┘                             │
│            ↓                                                        │
│      ┌────────────────────────────────┐                             │
│      │  RESULTS & CHECKPOINTS         │                             │
│      │  • Model weights               │                             │
│      │  • Metrics JSON                │                             │
│      │  • Training logs               │                             │
│      └────────────────────────────────┘                             │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

## Data Flow Pipeline

```
┌──────────────────┐
│  Raw OHLCV Data  │
│  (Binance API    │
│   or CSV)        │
└────────┬─────────┘
         │
         ↓
┌──────────────────────────────┐
│  Data Cleaning & Validation  │
│  • Handle missing values     │
│  • Remove duplicates         │
│  • Check data integrity      │
└────────┬─────────────────────┘
         │
         ↓
┌──────────────────────────────┐
│  Feature Engineering         │
│  • Log returns               │
│  • ATR, Bollinger Bands      │
│  • RSI, MACD, OBV            │
│  • VWAP, Volume proxies      │
└────────┬─────────────────────┘
         │
         ↓
┌──────────────────────────────┐
│  Stationarity Transform      │
│  • Robust scaling (IQR)      │
│  • Differentiation           │
│  • Normalization             │
└────────┬─────────────────────┘
         │
         ↓
┌──────────────────────────────┐
│  Sequence Creation           │
│  • Lookback window: 60       │
│  • Prediction horizon: 12    │
│  • Sliding window            │
└────────┬─────────────────────┘
         │
         ↓
┌──────────────────────────────┐
│  Target Computation          │
│  • High_max = max(h[t:t+12]) │
│  • Low_min = min(l[t:t+12])  │
└────────┬─────────────────────┘
         │
         ↓
┌──────────────────────────────┐
│  Temporal Train/Val/Test     │
│  • Train: 2020-2022 (60%)   │
│  • Val: 2023 (20%)          │
│  • Test: 2024 (20%)         │
└────────┬─────────────────────┘
         │
         ↓
┌──────────────────────────────┐
│  PyTorch DataLoaders         │
│  • Batch size: 32            │
│  • Shuffle training          │
│  • No shuffle val/test       │
└──────────────────────────────┘
```

## Loss Function Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                   HYBRID BOUNDARY LOSS                      │
├──────────────────────────────────────────────────────────────┤
│                                                              │
│  L_total = γ × L_UMSE + (1-γ) × L_Pinball                   │
│            │              │                                  │
│            └──────────────┴──────────────┐                   │
│                                          ↓                   │
│         ┌────────────────────────────────────────┐           │
│         │   UNILATERAL MEAN SQUARED ERROR (UMSE) │           │
│         ├────────────────────────────────────────┤           │
│         │                                        │           │
│         │  For LOW boundary (Stop-Loss):        │           │
│         │  • Want: pred_low ≤ actual_low        │           │
│         │  • If pred_low > actual_low (error):  │           │
│         │    L = MSE × 4.0  ← PENALIZE!         │           │
│         │  • If pred_low ≤ actual_low (safe):   │           │
│         │    L = MSE × 0.1  ← ACCEPT            │           │
│         │                                        │           │
│         │  For HIGH boundary (Take-Profit):     │           │
│         │  • Want: pred_high ≥ actual_high      │           │
│         │  • If pred_high < actual_high (error):│           │
│         │    L = MSE × 4.0  ← PENALIZE!         │           │
│         │  • If pred_high ≥ actual_high (safe): │           │
│         │    L = MSE × 0.1  ← ACCEPT            │           │
│         │                                        │           │
│         └────────────────────────────────────────┘           │
│                                                              │
│         ┌────────────────────────────────────────┐           │
│         │     PINBALL (QUANTILE) LOSS            │           │
│         ├────────────────────────────────────────┤           │
│         │                                        │           │
│         │  For HIGH boundary (τ=0.90):           │           │
│         │  • Target 90th percentile              │           │
│         │  • Asymmetric penalty on quantiles     │           │
│         │                                        │           │
│         │  For LOW boundary (τ=0.10):            │           │
│         │  • Target 10th percentile              │           │
│         │  • Asymmetric penalty on quantiles     │           │
│         │                                        │           │
│         │  L_τ(y, ŷ) = τ(y-ŷ)  if y≥ŷ          │           │
│         │              (τ-1)(y-ŷ) if y<ŷ        │           │
│         │                                        │           │
│         └────────────────────────────────────────┘           │
│                                                              │
│  Key Insight:                                                │
│  • UMSE ensures risk management (no breaches)               │
│  • Pinball ensures statistical soundness (percentiles)      │
│  • Combined: practical + theoretical                        │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

## Training Pipeline

```
┌─────────────────────────────────────┐
│  Initialize Model & Hyperparameters │
│  • Weights: Kaiming initialization  │
│  • Learning rate: 1e-3              │
│  • Optimizer: Adam with weight decay│
└────────────┬────────────────────────┘
             │
             ↓
┌─────────────────────────────────────┐
│  Main Training Loop                 │
│  (Up to 100 epochs)                 │
└────────────┬────────────────────────┘
             │
        ┌────┴─────┐
        │  For each│
        │  epoch   │
        ↓          │
┌─────────────────────────────────────┐
│  Train Phase                        │
│  • Iterate through training batches │
│  • Forward pass through model       │
│  • Compute hybrid loss              │
│  • Backpropagation                  │
│  • Gradient clipping (norm=1.0)    │
│  • Optimizer step (Adam update)     │
│  • Track avg loss                   │
└────────────┬────────────────────────┘
             │
             ↓
┌─────────────────────────────────────┐
│  Validation Phase                   │
│  • No gradient computation          │
│  • Forward pass on val data         │
│  • Compute validation loss          │
│  • Track metrics (optional)         │
└────────────┬────────────────────────┘
             │
             ↓
┌─────────────────────────────────────┐
│  Early Stopping Check               │
│  • Compare val_loss to best         │
│  • If improving: save checkpoint    │
│  • If stagnant: increment counter   │
│  • If counter ≥ patience: STOP      │
└────────────┬────────────────────────┘
             │
        └────┴─────┐
                   ↓
             ┌─────────────┐
             │ Save Results│
             │ & History   │
             └─────────────┘
```

## Evaluation & Backtesting Flow

```
┌──────────────────────────────┐
│  Get Test Set Predictions    │
│  • Forward pass on test data │
│  • Retrieve attention weights│
│  • Extract boundary forecasts│
└────────────┬─────────────────┘
             │
      ┌──────┴──────┐
      │             │
      ↓             ↓
┌──────────────┐  ┌────────────────┐
│  METRICS     │  │  BACKTESTING   │
│              │  │                │
│ • Coverage   │  │ 1. Initialize  │
│ • Efficiency │  │    position    │
│ • Winkler    │  │                │
│ • MAE/RMSE   │  │ 2. Monitor     │
│              │  │    price vs    │
│ vs Baselines:│  │    boundaries  │
│ • ATR        │  │                │
│ • Vanilla    │  │ 3. Execute     │
│   LSTM       │  │    trades at   │
│              │  │    signals     │
└──────────────┘  │                │
                  │ 4. Compute     │
                  │    P&L, DD,    │
                  │    Sharpe      │
                  │                │
                  │ Compare with:  │
                  │ • Buy & Hold   │
                  │ • ATR Strategy │
                  └────────────────┘
      │             │
      └──────┬──────┘
             │
             ↓
      ┌──────────────────┐
      │  Save Results    │
      │  to logs/        │
      │  results.json    │
      └──────────────────┘
```

## Module Dependencies Graph

```
                    ┌──────────────┐
                    │ configs/     │
                    │ config.py    │
                    └──────┬───────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ↓                  ↓                  ↓
    ┌────────┐      ┌────────────┐      ┌──────────┐
    │ data/  │      │ models/    │      │ training/│
    │loader  │      │ hybrid_    │      │ loss_    │
    └────┬───┘      │ model.py   │      │ fns.py   │
         │          └────┬───────┘      └────┬─────┘
         │               │                   │
         ↓               │                   │
    ┌──────────┐         │                   │
    │ data/    │         │                   │
    │ dataset  │         │                   │
    └────┬─────┘         │                   │
         │               │                   │
         └───────┬───────┼───────────────────┘
                 │       │
                 ↓       ↓
            ┌──────────────────┐
            │ training/        │
            │ trainer.py       │
            └────────┬─────────┘
                     │
              ┌──────┴──────┐
              │             │
              ↓             ↓
        ┌──────────┐  ┌───────────┐
        │evaluation│  │ utils/    │
        │/metrics  │  │ helpers   │
        └────┬─────┘  └─────┬─────┘
             │              │
             └──────┬───────┘
                    │
                    ↓
            ┌──────────────┐
            │ main.py      │
            │ examples.py  │
            │ quickstart.py│
            └──────────────┘
```

## Configuration Hierarchy

```
┌─────────────────────────────────────┐
│         config.py (Central)         │
├─────────────────────────────────────┤
│                                     │
│  ├─ data:                           │
│  │  ├─ symbol (BTC/USDT)            │
│  │  ├─ interval (1h)                │
│  │  ├─ lookback (60)                │
│  │  └─ horizon (12)                 │
│  │                                  │
│  ├─ model:                          │
│  │  ├─ input_dim (14)               │
│  │  ├─ hidden_dim (128)             │
│  │  ├─ cnn_filters ([64, 128])      │
│  │  └─ dropout (0.2)                │
│  │                                  │
│  ├─ loss:                           │
│  │  ├─ gamma (0.6)                  │
│  │  ├─ penalty_weight (4.0)         │
│  │  ├─ tau_high (0.90)              │
│  │  └─ tau_low (0.10)               │
│  │                                  │
│  ├─ training:                       │
│  │  ├─ learning_rate (1e-3)         │
│  │  ├─ batch_size (32)              │
│  │  ├─ epochs (100)                 │
│  │  └─ early_stopping_patience (20) │
│  │                                  │
│  └─ backtest:                       │
│     ├─ initial_capital (100000)     │
│     ├─ position_size (0.1)          │
│     └─ slippage (0.0001)            │
│                                     │
└─────────────────────────────────────┘
```

## Error Handling & Validation

```
┌─────────────────────────────────────┐
│    Input Validation Layer           │
├─────────────────────────────────────┤
│ • Check OHLCV data format           │
│ • Validate feature dimensions       │
│ • Verify sequence shapes            │
│ • Confirm normalization ranges      │
└────────────┬────────────────────────┘
             │
             ↓
┌─────────────────────────────────────┐
│    Model Layer Validation           │
├─────────────────────────────────────┤
│ • Verify input/output shapes        │
│ • Check tensor device placement     │
│ • Monitor gradient flow             │
│ • Catch NaN/Inf values              │
└────────────┬────────────────────────┘
             │
             ↓
┌─────────────────────────────────────┐
│    Training Loop Safety             │
├─────────────────────────────────────┤
│ • Gradient clipping (norm ≤ 1.0)   │
│ • Loss value monitoring             │
│ • Checkpoint saving on improvement  │
│ • Early stopping on stagnation      │
└────────────┬────────────────────────┘
             │
             ↓
┌─────────────────────────────────────┐
│    Evaluation Safety                │
├─────────────────────────────────────┤
│ • No gradients in eval mode         │
│ • Metric range validation           │
│ • Backtest balance tracking         │
│ • Result bounds checking            │
└─────────────────────────────────────┘
```

---

**Design Philosophy**: Modular, production-ready, extensively documented, with clear separation of concerns.
