"""
Backtesting engine for trading strategy using boundary predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple
from dataclasses import dataclass


@dataclass
class TradeResult:
    """Result of a single trade."""
    entry_price: float
    exit_price: float
    high: float
    low: float
    return_pct: float
    took_profit: bool
    stopped_out: bool
    duration: int


class BacktestEngine:
    """
    Simple event-driven backtester using predicted boundaries.
    Strategy: Buy when price touches low boundary, exit at high or stop-loss.
    """
    
    def __init__(self, initial_capital: float = 100000.0,
                 position_size: float = 0.1, slippage: float = 0.0001):
        """
        Args:
            initial_capital: Starting capital
            position_size: Fraction of capital per trade
            slippage: Execution slippage as fraction
        """
        self.initial_capital = initial_capital
        self.position_size = position_size
        self.slippage = slippage
    
    def backtest(self, close_prices: np.ndarray, pred_high: np.ndarray,
                 pred_low: np.ndarray) -> Dict:
        """
        Run backtest simulation.
        
        Args:
            close_prices: Array of close prices
            pred_high: Predicted high boundaries
            pred_low: Predicted low boundaries
        
        Returns:
            Backtest results dictionary
        """
        trades = []
        capital = self.initial_capital
        in_trade = False
        entry_price = 0
        entry_idx = 0
        pred_high_at_entry = 0
        pred_low_at_entry = 0
        
        for i in range(len(close_prices) - 1):
            current_price = close_prices[i]
            next_price = close_prices[i + 1]
            
            if not in_trade:
                # Entry: Buy at predicted low with slippage
                entry_price = pred_low[i] * (1 + self.slippage)
                entry_idx = i
                pred_high_at_entry = pred_high[i]
                pred_low_at_entry = pred_low[i]
                in_trade = True
            else:
                # Check exit conditions
                if next_price >= pred_high_at_entry:
                    # Take profit
                    exit_price = pred_high_at_entry * (1 - self.slippage)
                    took_profit = True
                    stopped_out = False
                elif next_price <= pred_low_at_entry:
                    # Stop loss
                    exit_price = pred_low_at_entry * (1 + self.slippage)
                    took_profit = False
                    stopped_out = True
                else:
                    # Continue holding
                    continue
                
                # Record trade
                return_pct = (exit_price - entry_price) / entry_price
                capital += capital * self.position_size * return_pct
                
                trade = TradeResult(
                    entry_price=entry_price,
                    exit_price=exit_price,
                    high=np.max(close_prices[entry_idx:i+1]),
                    low=np.min(close_prices[entry_idx:i+1]),
                    return_pct=return_pct,
                    took_profit=took_profit,
                    stopped_out=stopped_out,
                    duration=i - entry_idx
                )
                trades.append(trade)
                in_trade = False
        
        # Calculate metrics
        if len(trades) == 0:
            return {
                'num_trades': 0,
                'num_wins': 0,
                'num_losses': 0,
                'win_rate': 0.0,
                'net_return': 0.0,
                'total_return_pct': 0.0,
                'gross_profit': 0.0,
                'gross_loss': 0.0,
                'profit_factor': 0.0,
                'sharpe_ratio': 0.0,
                'max_drawdown': 0.0,
                'final_capital': capital,
                'trades': []
            }
        
        returns = np.array([t.return_pct for t in trades])
        wins = np.sum(returns > 0)
        losses = np.sum(returns <= 0)
        
        gross_profit = np.sum(returns[returns > 0])
        gross_loss = np.abs(np.sum(returns[returns <= 0]))
        
        # Sharpe Ratio (annualized)
        if len(returns) > 1:
            daily_returns = returns  # Assuming these are daily
            annual_factor = 252
            sharpe = np.sqrt(annual_factor) * (np.mean(returns) / np.std(returns + 1e-8))
        else:
            sharpe = 0.0
        
        # Maximum Drawdown
        equity_curve = self.initial_capital * np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_dd = np.abs(np.min(drawdown))
        
        return {
            'num_trades': len(trades),
            'num_wins': wins,
            'num_losses': losses,
            'win_rate': wins / max(len(trades), 1),
            'net_return': np.sum(returns),
            'total_return_pct': (capital - self.initial_capital) / self.initial_capital * 100,
            'gross_profit': gross_profit,
            'gross_loss': gross_loss,
            'profit_factor': gross_profit / max(gross_loss, 1e-8),
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'final_capital': capital,
            'trades': trades
        }


class BuyHoldBaseline:
    """Buy and hold strategy for comparison."""
    
    @staticmethod
    def backtest(close_prices: np.ndarray, initial_capital: float = 100000.0) -> Dict:
        """
        Simple buy and hold backtest.
        
        Args:
            close_prices: Array of close prices
            initial_capital: Starting capital
        
        Returns:
            Backtest results
        """
        entry_price = close_prices[0]
        exit_price = close_prices[-1]
        
        return_pct = (exit_price - entry_price) / entry_price
        final_capital = initial_capital * (1 + return_pct)
        
        # Compute Sharpe (daily)
        returns = np.diff(close_prices) / close_prices[:-1]
        annual_factor = 252
        sharpe = np.sqrt(annual_factor) * (np.mean(returns) / np.std(returns + 1e-8))
        
        # Maximum drawdown
        equity_curve = initial_capital * np.cumprod(1 + returns)
        running_max = np.maximum.accumulate(equity_curve)
        drawdown = (equity_curve - running_max) / running_max
        max_dd = np.abs(np.min(drawdown))
        
        return {
            'strategy': 'Buy & Hold',
            'total_return_pct': return_pct * 100,
            'final_capital': final_capital,
            'sharpe_ratio': sharpe,
            'max_drawdown': max_dd,
            'net_return': return_pct
        }
