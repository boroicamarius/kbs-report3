"""
Training loop with early stopping, checkpointing, and evaluation.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Tuple
import json


class Trainer:
    """
    Trainer for boundary prediction models.
    """
    
    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: nn.Module, device: str = 'cpu',
                 checkpoint_dir: str = './checkpoints'):
        """
        Args:
            model: Neural network model
            optimizer: PyTorch optimizer
            loss_fn: Loss function
            device: 'cpu' or 'cuda'
            checkpoint_dir: Directory for saving checkpoints
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.device = device
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'epochs': []
        }
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            train_loader: DataLoader for training data
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (X, y_high, y_low) in enumerate(train_loader):
            X = X.to(self.device)
            y_high = y_high.to(self.device)
            y_low = y_low.to(self.device)
            
            # Forward pass
            if hasattr(self.model, 'head_high'):  # DualHeadHybrid
                pred_high, pred_low, _ = self.model(X)
                loss = self.loss_fn(pred_high, y_high.unsqueeze(-1),
                                   pred_low, y_low.unsqueeze(-1))
            else:  # Vanilla LSTM baseline
                pred_price = self.model(X)
                loss = self.loss_fn(pred_price, y_high.unsqueeze(-1))  # Use high as target
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def evaluate(self, val_loader: DataLoader) -> float:
        """
        Evaluate on validation set.
        
        Args:
            val_loader: DataLoader for validation data
        
        Returns:
            Average validation loss
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for X, y_high, y_low in val_loader:
                X = X.to(self.device)
                y_high = y_high.to(self.device)
                y_low = y_low.to(self.device)
                
                # Forward pass
                if hasattr(self.model, 'head_high'):
                    pred_high, pred_low, _ = self.model(X)
                    loss = self.loss_fn(pred_high, y_high.unsqueeze(-1),
                                       pred_low, y_low.unsqueeze(-1))
                else:
                    pred_price = self.model(X)
                    loss = self.loss_fn(pred_price, y_high.unsqueeze(-1))
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def fit(self, train_loader: DataLoader, val_loader: DataLoader,
            epochs: int = 100, early_stopping_patience: int = 20,
            verbose: bool = True) -> Dict:
        """
        Train model with early stopping.
        
        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader
            epochs: Maximum number of epochs
            early_stopping_patience: Patience for early stopping
            verbose: Print progress
        
        Returns:
            Training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        best_epoch = 0
        
        for epoch in range(epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            
            # Evaluate
            val_loss = self.evaluate(val_loader)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['epochs'].append(epoch + 1)
            
            # Early stopping check
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_epoch = epoch + 1
                
                # Save checkpoint
                self.save_checkpoint(epoch + 1, best=True)
                improvement = "✓ IMPROVED"
            else:
                patience_counter += 1
                improvement = ""
            
            # Show progress every epoch if verbose
            if verbose:
                pct_complete = ((epoch + 1) / epochs) * 100
                status = f"Epoch {epoch + 1:3d}/{epochs} | Train Loss: {train_loss:10.6f} | Val Loss: {val_loss:10.6f} | Patience: {patience_counter}/{early_stopping_patience} {improvement}"
                print(status)
            
            if patience_counter >= early_stopping_patience:
                if verbose:
                    print(f"\n✓ Early stopping at epoch {epoch + 1} (no improvement for {early_stopping_patience} epochs)")
                break
        
        return {
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'history': self.history
        }
    
    def save_checkpoint(self, epoch: int, best: bool = False) -> str:
        """
        Save model checkpoint.
        
        Args:
            epoch: Epoch number
            best: Whether this is the best model
        
        Returns:
            Path to checkpoint
        """
        filename = 'best_model.pt' if best else f'checkpoint_epoch_{epoch}.pt'
        filepath = self.checkpoint_dir / filename
        
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history
        }, filepath)
        
        return str(filepath)
    
    def load_checkpoint(self, filepath: str):
        """
        Load model from checkpoint.
        
        Args:
            filepath: Path to checkpoint file
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.history = checkpoint['history']
        
        print(f"Loaded checkpoint from {filepath}")


class EarlyStoppingCallback:
    """
    Callback for early stopping during training.
    """
    
    def __init__(self, patience: int = 20, min_delta: float = 1e-4):
        """
        Args:
            patience: Number of epochs with no improvement to wait before stopping
            min_delta: Minimum change to qualify as an improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
    
    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.
        
        Args:
            val_loss: Current validation loss
        
        Returns:
            True if training should stop, False otherwise
        """
        if self.best_loss is None:
            self.best_loss = val_loss
            return False
        
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            return False
        else:
            self.counter += 1
            return self.counter >= self.patience


def get_predictions(model: nn.Module, data_loader: DataLoader,
                   device: str = 'cpu') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Get predictions from model on a dataset.
    
    Args:
        model: Trained model
        data_loader: DataLoader
        device: Device to use
    
    Returns:
        (predictions_high, predictions_low, attention_weights or None)
    """
    model.eval()
    all_pred_high = []
    all_pred_low = []
    all_attn = []
    
    with torch.no_grad():
        for X, _, _ in data_loader:
            X = X.to(device)
            
            if hasattr(model, 'head_high'):  # DualHeadHybrid
                pred_high, pred_low, attn = model(X)
                all_pred_high.append(pred_high.cpu().numpy())
                all_pred_low.append(pred_low.cpu().numpy())
                all_attn.append(attn.cpu().numpy())
            else:  # Vanilla LSTM
                pred_price = model(X)
                all_pred_high.append(pred_price.cpu().numpy())
                all_pred_low.append(pred_price.cpu().numpy())
    
    pred_high = np.concatenate(all_pred_high, axis=0).squeeze()
    pred_low = np.concatenate(all_pred_low, axis=0).squeeze()
    attn = np.concatenate(all_attn, axis=0) if all_attn else None
    
    return pred_high, pred_low, attn
