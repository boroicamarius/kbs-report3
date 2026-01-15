"""
Baseline models for comparison: ATR-based and Vanilla LSTM.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd


class ATRBaseline:
    """
    Static ATR-based boundary prediction baseline.
    Predicts High = Close + k*ATR and Low = Close - k*ATR
    """
    
    def __init__(self, k: float = 2.0):
        """
        Args:
            k: Multiplier for ATR
        """
        self.k = k
    
    def predict(self, close_prices: np.ndarray, atr_values: np.ndarray) -> tuple:
        """
        Predict boundaries using ATR.
        
        Args:
            close_prices: Array of close prices
            atr_values: Array of ATR values
        
        Returns:
            (pred_high, pred_low)
        """
        pred_high = close_prices + self.k * atr_values
        pred_low = close_prices - self.k * atr_values
        
        return pred_high, pred_low


class VanillaLSTM(nn.Module):
    """
    Vanilla LSTM for scalar price prediction baseline.
    Predicts next close price, with boundaries inferred from prediction error variance.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, 
                 num_layers: int = 2, dropout: float = 0.2):
        """
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout rate
        """
        super(VanillaLSTM, self).__init__()
        
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, seq_len, features]
        
        Returns:
            Predicted closing price [batch, 1]
        """
        lstm_out, (h_n, c_n) = self.lstm(x)
        
        # Use last hidden state
        last_hidden = h_n[-1]  # [batch, hidden_dim]
        
        # Predict closing price
        pred_close = self.fc(last_hidden)
        
        return pred_close
