"""
Custom layers for the hybrid CNN-BiLSTM-Attention model.
"""

import torch
import torch.nn as nn


class TemporalAttention(nn.Module):
    """
    Temporal Attention mechanism for time series.
    
    Computes weighted sum of LSTM hidden states to focus on important time steps.
    """
    
    def __init__(self, hidden_dim: int):
        """
        Args:
            hidden_dim: Dimension of LSTM hidden state
        """
        super(TemporalAttention, self).__init__()
        self.hidden_dim = hidden_dim
        self.attention = nn.Linear(hidden_dim, 1)
    
    def forward(self, lstm_outputs: torch.Tensor) -> tuple:
        """
        Compute attention weights and context vector.
        
        Args:
            lstm_outputs: Tensor of shape [batch, seq_len, hidden_dim]
        
        Returns:
            context: Weighted sum of all hidden states [batch, hidden_dim]
            attention_weights: Attention weights [batch, seq_len]
        """
        # Compute importance scores (logits)
        e = torch.tanh(self.attention(lstm_outputs))  # [batch, seq_len, 1]
        
        # Apply softmax to get attention weights
        alpha = torch.softmax(e.squeeze(-1), dim=1)  # [batch, seq_len]
        
        # Compute context vector as weighted sum
        context = torch.sum(alpha.unsqueeze(-1) * lstm_outputs, dim=1)  # [batch, hidden_dim]
        
        return context, alpha


class CausalConv1d(nn.Module):
    """
    1D Convolution with causal padding (no information leakage from future).
    """
    
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, 
                 dilation: int = 1, **kwargs):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Size of convolutional kernel
            dilation: Dilation for dilated convolutions
        """
        super(CausalConv1d, self).__init__()
        self.dilation = dilation
        self.kernel_size = kernel_size
        
        # Causal padding: pad on the left only
        self.left_pad = dilation * (kernel_size - 1)
        
        self.conv1d = nn.Conv1d(
            in_channels, out_channels, kernel_size,
            dilation=dilation, **kwargs
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, channels, seq_len]
        
        Returns:
            Output tensor with causal padding
        """
        x = torch.nn.functional.pad(x, (self.left_pad, 0))
        return self.conv1d(x)


class CNNFeatureExtractor(nn.Module):
    """
    1D CNN for extracting local, shift-invariant features from time series.
    """
    
    def __init__(self, input_dim: int, num_filters: list, kernel_size: int = 3, 
                 dropout: float = 0.2):
        """
        Args:
            input_dim: Number of input features
            num_filters: List of filter sizes for each layer
            kernel_size: Kernel size for convolutions
            dropout: Dropout rate
        """
        super(CNNFeatureExtractor, self).__init__()
        
        self.layers = nn.ModuleList()
        
        in_channels = input_dim
        for out_channels in num_filters:
            self.layers.append(nn.Sequential(
                CausalConv1d(in_channels, out_channels, kernel_size, padding=0),
                nn.ReLU(),
                nn.BatchNorm1d(out_channels),
                nn.Dropout(dropout)
            ))
            in_channels = out_channels
        
        self.output_dim = num_filters[-1]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor [batch, seq_len, features]
        
        Returns:
            Extracted features [batch, seq_len, output_dim]
        """
        # Permute for CNN: [batch, features, seq_len]
        x = x.permute(0, 2, 1)
        
        for layer in self.layers:
            x = layer(x)
        
        # Permute back: [batch, seq_len, features]
        x = x.permute(0, 2, 1)
        
        return x


class DualHeadHybrid(nn.Module):
    """
    Dual-Head Hybrid Architecture for Boundary Prediction.
    
    Components:
    1. CNN Feature Extractor: Learns local patterns
    2. BiLSTM: Captures temporal dependencies
    3. Temporal Attention: Focuses on important time steps
    4. Dual Heads: Separate predictions for high/low boundaries
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 128, 
                 cnn_filters: list = None, lstm_layers: int = 2,
                 dropout: float = 0.2, bidirectional: bool = True):
        """
        Args:
            input_dim: Number of input features
            hidden_dim: Hidden dimension for LSTM
            cnn_filters: List of CNN filter sizes
            lstm_layers: Number of LSTM layers
            dropout: Dropout rate
            bidirectional: Use bidirectional LSTM
        """
        super(DualHeadHybrid, self).__init__()
        
        if cnn_filters is None:
            cnn_filters = [64, 128]
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.bidirectional = bidirectional
        
        # 1. CNN Feature Extractor
        self.cnn = CNNFeatureExtractor(input_dim, cnn_filters, kernel_size=3, dropout=dropout)
        cnn_output_dim = self.cnn.output_dim
        
        # 2. BiLSTM Temporal Processor
        self.lstm = nn.LSTM(
            input_size=cnn_output_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        # Adjust hidden dimension for bidirectional LSTM
        lstm_output_dim = hidden_dim * 2 if bidirectional else hidden_dim
        
        # 3. Temporal Attention
        self.attention = TemporalAttention(lstm_output_dim)
        
        # 4. Dual Heads (High and Low Boundaries)
        self.head_high = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
        
        self.head_low = nn.Sequential(
            nn.Linear(lstm_output_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x: torch.Tensor) -> tuple:
        """
        Forward pass through the entire architecture.
        
        Args:
            x: Input tensor [batch, seq_len, features]
        
        Returns:
            pred_high: Predicted high boundaries [batch, 1]
            pred_low: Predicted low boundaries [batch, 1]
            attention_weights: Attention weights [batch, seq_len]
        """
        # 1. CNN Feature Extraction
        cnn_out = self.cnn(x)  # [batch, seq_len, cnn_output_dim]
        
        # 2. BiLSTM Processing
        lstm_out, (h_n, c_n) = self.lstm(cnn_out)  # [batch, seq_len, lstm_output_dim]
        
        # 3. Temporal Attention
        context, attn_weights = self.attention(lstm_out)  # [batch, lstm_output_dim], [batch, seq_len]
        
        # 4. Dual Head Prediction
        pred_high = self.head_high(context)  # [batch, 1]
        pred_low = self.head_low(context)    # [batch, 1]
        
        return pred_high, pred_low, attn_weights
