"""
Binance Data Loader and Preprocessing Module
Handles OHLCV data fetching, feature engineering, and stationarity transformations.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# Try to import talib, fall back to NumPy implementations if unavailable
try:
    import talib
    TALIB_AVAILABLE = True
except ImportError:
    print("Warning: talib not available. Using NumPy implementations instead.")
    TALIB_AVAILABLE = False


class BinanceDataLoader:
    """Load and preprocess OHLCV data from Binance via CCXT or CSV files."""
    
    def __init__(self, data_dir: str = './data/raw'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_csv(self, filepath: str) -> pd.DataFrame:
        """Load OHLCV data from CSV file."""
        df = pd.read_csv(filepath, parse_dates=['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        return df
    
    def fetch_binance_data(self, symbol: str, interval: str = '1h', 
                          start_date: str = '2020-01-01', 
                          end_date: str = '2024-12-31') -> pd.DataFrame:
        """
        Fetch OHLCV data from Binance using CCXT.
        
        Args:
            symbol: Trading pair (e.g., 'BTC/USDT')
            interval: Candle interval (e.g., '1h', '4h', '1d')
            start_date: Start date for historical data
            end_date: End date for historical data
        
        Returns:
            DataFrame with OHLCV data
        """
        try:
            import ccxt
        except ImportError:
            raise ImportError("CCXT library required. Install via: pip install ccxt")
        
        exchange = ccxt.binance()
        
        # Convert dates to milliseconds
        start_timestamp = int(pd.Timestamp(start_date).timestamp() * 1000)
        end_timestamp = int(pd.Timestamp(end_date).timestamp() * 1000)
        
        # Map interval to CCXT format
        interval_map = {
            '1h': '1h', '4h': '4h', '1d': '1d',
            '1m': '1m', '5m': '5m', '15m': '15m', '30m': '30m'
        }
        ccxt_interval = interval_map.get(interval, '1h')
        
        all_candles = []
        current_timestamp = start_timestamp
        
        while current_timestamp < end_timestamp:
            try:
                candles = exchange.fetch_ohlcv(symbol, ccxt_interval, current_timestamp, limit=1000)
                if not candles:
                    break
                all_candles.extend(candles)
                current_timestamp = candles[-1][0] + 1
            except Exception as e:
                print(f"Error fetching data: {e}")
                break
        
        # Convert to DataFrame
        df = pd.DataFrame(
            all_candles,
            columns=['timestamp', 'open', 'high', 'low', 'close', 'volume']
        )
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        # Remove duplicates and sort
        df = df.drop_duplicates(subset=['timestamp']).sort_values('timestamp').reset_index(drop=True)
        
        # Save to CSV
        output_path = self.data_dir / f"{symbol.replace('/', '_')}_{interval}.csv"
        df.to_csv(output_path, index=False)
        print(f"Data saved to {output_path}")
        
        return df


class FeatureEngineer:
    """Feature engineering pipeline for time series data."""
    
    @staticmethod
    def compute_log_returns(df: pd.DataFrame, price_col: str = 'close') -> pd.Series:
        """Compute log returns for stationarity."""
        return np.log(df[price_col] / df[price_col].shift(1))
    
    @staticmethod
    def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
        """Compute Average True Range (ATR)."""
        high = df['high'].values
        low = df['low'].values
        close = df['close'].values
        
        if TALIB_AVAILABLE:
            atr = talib.ATR(high, low, close, timeperiod=period)
        else:
            # NumPy fallback
            tr = np.zeros(len(close))
            tr[0] = high[0] - low[0]
            for i in range(1, len(close)):
                tr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
            atr = pd.Series(tr).rolling(period).mean().values
        
        return pd.Series(atr, index=df.index)
    
    @staticmethod
    def compute_bollinger_bands(df: pd.DataFrame, period: int = 20, std_dev: int = 2):
        """Compute Bollinger Bands."""
        close = df['close'].values
        
        if TALIB_AVAILABLE:
            upper, middle, lower = talib.BBANDS(close, timeperiod=period, nbdevup=std_dev, nbdevdn=std_dev)
        else:
            # NumPy fallback
            middle = pd.Series(close).rolling(period).mean().values
            std = pd.Series(close).rolling(period).std().values
            upper = middle + (std_dev * std)
            lower = middle - (std_dev * std)
        
        # Compute band width as percentage of middle
        bbw = ((upper - lower) / (middle + 1e-8)) * 100
        
        return pd.Series(upper, index=df.index), pd.Series(middle, index=df.index), \
               pd.Series(lower, index=df.index), pd.Series(bbw, index=df.index)
    
    @staticmethod
    def compute_rsi(df: pd.DataFrame, period: int = 9) -> pd.Series:
        """Compute Relative Strength Index."""
        close = df['close'].values
        
        if TALIB_AVAILABLE:
            rsi = talib.RSI(close, timeperiod=period)
        else:
            # NumPy fallback
            deltas = np.diff(close)
            seed = deltas[:period+1]
            up = seed[seed >= 0].sum() / period
            down = -seed[seed < 0].sum() / period
            rs = up / (down + 1e-8)
            rsi = np.zeros_like(close)
            rsi[:period] = 100. - 100. / (1. + rs)
            
            for i in range(period, len(close)):
                delta = close[i] - close[i-1]
                if delta > 0:
                    upval = delta
                    downval = 0.
                else:
                    upval = 0.
                    downval = -delta
                
                up = (up * (period - 1) + upval) / period
                down = (down * (period - 1) + downval) / period
                rs = up / (down + 1e-8)
                rsi[i] = 100. - 100. / (1. + rs)
        
        return pd.Series(rsi, index=df.index)
    
    @staticmethod
    def compute_macd(df: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9):
        """Compute MACD."""
        close = df['close'].values
        
        if TALIB_AVAILABLE:
            macd, signal_line, hist = talib.MACD(close, fastperiod=fast, slowperiod=slow, signalperiod=signal)
        else:
            # NumPy fallback
            fast_ema = pd.Series(close).ewm(span=fast).mean().values
            slow_ema = pd.Series(close).ewm(span=slow).mean().values
            macd = fast_ema - slow_ema
            signal_line = pd.Series(macd).ewm(span=signal).mean().values
            hist = macd - signal_line
        
        return pd.Series(macd, index=df.index), pd.Series(signal_line, index=df.index), \
               pd.Series(hist, index=df.index)
    
    @staticmethod
    def compute_obv(df: pd.DataFrame) -> pd.Series:
        """Compute On-Balance Volume."""
        close = df['close'].values
        volume = df['volume'].values
        
        if TALIB_AVAILABLE:
            obv = talib.OBV(close, volume)
        else:
            # NumPy fallback
            obv = np.zeros_like(close)
            obv[0] = volume[0]
            for i in range(1, len(close)):
                if close[i] > close[i-1]:
                    obv[i] = obv[i-1] + volume[i]
                elif close[i] < close[i-1]:
                    obv[i] = obv[i-1] - volume[i]
                else:
                    obv[i] = obv[i-1]
        
        return pd.Series(obv, index=df.index)
    
    @staticmethod
    def compute_vwap(df: pd.DataFrame) -> pd.Series:
        """Compute Volume-Weighted Average Price."""
        typical_price = (df['high'] + df['low'] + df['close']) / 3
        cumsum_tp_vol = (typical_price * df['volume']).cumsum()
        cumsum_vol = df['volume'].cumsum()
        vwap = cumsum_tp_vol / cumsum_vol
        return pd.Series(vwap.values, index=df.index)
    
    @staticmethod
    def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Create full feature set.
        
        Args:
            df: DataFrame with OHLCV data
        
        Returns:
            DataFrame with engineered features
        """
        df = df.copy()
        
        # Basic features
        df['log_return'] = FeatureEngineer.compute_log_returns(df)
        df['price_change_pct'] = df['close'].pct_change() * 100
        
        # Volatility
        df['atr'] = FeatureEngineer.compute_atr(df, period=14)
        df['atr_normalized'] = df['atr'] / df['close']
        
        bb_upper, bb_middle, bb_lower, bbw = FeatureEngineer.compute_bollinger_bands(df, period=20)
        df['bb_upper'] = bb_upper
        df['bb_middle'] = bb_middle
        df['bb_lower'] = bb_lower
        df['bb_width'] = bbw
        
        # Momentum
        df['rsi_9'] = FeatureEngineer.compute_rsi(df, period=9)
        df['rsi_14'] = FeatureEngineer.compute_rsi(df, period=14)
        
        macd, signal, hist = FeatureEngineer.compute_macd(df)
        df['macd'] = macd
        df['macd_signal'] = signal
        df['macd_hist'] = hist
        
        # Volume
        df['volume_normalized'] = df['volume'] / df['volume'].rolling(20).mean()
        df['obv'] = FeatureEngineer.compute_obv(df)
        df['obv_normalized'] = df['obv'] / df['obv'].rolling(20).mean()
        
        vwap = FeatureEngineer.compute_vwap(df)
        df['vwap'] = vwap
        df['vwap_deviation'] = ((df['close'] - vwap) / vwap) * 100
        
        # Higher timeframe features (for context)
        df['high_24h'] = df['high'].rolling(24).max()
        df['low_24h'] = df['low'].rolling(24).min()
        df['close_ma7'] = df['close'].rolling(7).mean()
        df['close_ma21'] = df['close'].rolling(21).mean()
        
        # Microstructure proxies
        df['quote_asset_volume'] = df['close'] * df['volume']
        df['num_trades'] = df['volume'] / (df['close'] * 0.001)  # Proxy: assuming avg trade size
        
        return df


class DataPreprocessor:
    """Preprocessing pipeline with stationarity, normalization, and windowing."""
    
    @staticmethod
    def robust_scale(data: np.ndarray, median: Optional[float] = None, 
                     iqr: Optional[float] = None) -> Tuple[np.ndarray, float, float]:
        """
        Robust scaling using median and IQR.
        
        Args:
            data: Input data to scale
            median: Pre-computed median (for inference)
            iqr: Pre-computed IQR (for inference)
        
        Returns:
            Scaled data, median, IQR
        """
        if median is None:
            median = np.nanmedian(data)
        if iqr is None:
            q75 = np.nanpercentile(data, 75)
            q25 = np.nanpercentile(data, 25)
            iqr = q75 - q25
        
        # Avoid division by zero
        iqr = iqr if iqr > 0 else 1.0
        scaled = (data - median) / iqr
        
        return scaled, median, iqr
    
    @staticmethod
    def prepare_features(df: pd.DataFrame, lookback: int = 60, horizon: int = 12):
        """
        Prepare features and targets for modeling.
        
        Args:
            df: DataFrame with engineered features
            lookback: Lookback window length
            horizon: Prediction horizon
        
        Returns:
            X (features), y_high, y_low, scaler_params
        """
        # Drop rows with NaN
        df = df.dropna().reset_index(drop=True)
        
        # Feature columns to use
        feature_cols = [
            'log_return', 'price_change_pct', 'atr_normalized',
            'bb_width', 'rsi_9', 'rsi_14', 'macd', 'macd_hist',
            'volume_normalized', 'obv_normalized', 'vwap_deviation',
            'close_ma7', 'close_ma21', 'quote_asset_volume'
        ]
        
        # Compute targets: max high and min low over horizon
        y_high = []
        y_low = []
        
        for i in range(len(df) - lookback - horizon):
            future_high = df['high'].iloc[i + lookback:i + lookback + horizon].max()
            future_low = df['low'].iloc[i + lookback:i + lookback + horizon].min()
            y_high.append(future_high)
            y_low.append(future_low)
        
        y_high = np.array(y_high)
        y_low = np.array(y_low)
        
        # Create sequences
        X = []
        for i in range(len(df) - lookback - horizon):
            seq = df[feature_cols].iloc[i:i + lookback].values
            X.append(seq)
        
        X = np.array(X)
        
        # Robust scaling per feature (using only training data stats if available)
        scaler_params = {}
        X_scaled = np.zeros_like(X, dtype=np.float32)
        
        for j, col in enumerate(feature_cols):
            col_data = X[:, :, j].flatten()
            col_scaled, median, iqr = DataPreprocessor.robust_scale(col_data)
            X_scaled[:, :, j] = col_scaled.reshape(X[:, :, j].shape)
            scaler_params[col] = {'median': median, 'iqr': iqr}
        
        return X_scaled, y_high, y_low, scaler_params, feature_cols
    
    @staticmethod
    def preprocess_pipeline(df: pd.DataFrame, lookback: int = 60, 
                          horizon: int = 12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline.
        
        Args:
            df: Raw OHLCV DataFrame
            lookback: Lookback window
            horizon: Prediction horizon
        
        Returns:
            X_scaled, y_high, y_low
        """
        # Engineer features
        df_features = FeatureEngineer.engineer_features(df)
        
        # Prepare sequences and targets
        X, y_high, y_low, _, _ = DataPreprocessor.prepare_features(df_features, lookback, horizon)
        
        return X, y_high, y_low
