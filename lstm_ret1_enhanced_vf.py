#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Advanced multi-horizon LSTM for Bitcoin price prediction.
Predicts 5-step ahead returns with enhanced technical features.
Objectives: Direction accuracy > 55%, Correlation > 0.2
Architecture: Stacked LSTM + robust normalization + technical analysis features
"""

import os, math, json, pickle, argparse, time
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Try importing ta-lib (if available), otherwise use manual calculations
try:
    import ta
    HAS_TA = True
except ImportError:
    HAS_TA = False
    print("Warning: ta-lib not available, using manual calculations")

# GPU configuration and optimizations
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.config.optimizer.set_jit(True)
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)

# ------------------------ utilities ------------------------
def mape(y_true, y_pred):
    """Calculate MAPE handling division by zero"""
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    eps = 1e-8
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)

def direction_accuracy(y_true_ret, y_pred_ret):
    """Calculate percentage of correct direction predictions"""
    signs_true = np.sign(y_true_ret)
    signs_pred = np.sign(y_pred_ret)
    return np.mean(signs_true == signs_pred) * 100.0

def calculate_rsi(prices, window=14):
    """Calculate RSI manually"""
    delta = prices.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.rolling(window=window, min_periods=1).mean()
    avg_loss = loss.rolling(window=window, min_periods=1).mean()
    rs = avg_gain / (avg_loss + 1e-8)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD manually"""
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_bollinger_bands(prices, window=20, num_std=2):
    """Calculate Bollinger Bands manually"""
    sma = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    upper_band = sma + (std * num_std)
    lower_band = sma - (std * num_std)
    bb_percent = (prices - lower_band) / (upper_band - lower_band)
    return upper_band, lower_band, bb_percent

def calculate_stochastic(high, low, close, k_window=14, d_window=3):
    """Calculate Stochastic oscillator manually"""
    lowest_low = low.rolling(window=k_window).min()
    highest_high = high.rolling(window=k_window).max()
    k_percent = 100 * ((close - lowest_low) / (highest_high - lowest_low + 1e-8))
    d_percent = k_percent.rolling(window=d_window).mean()
    return k_percent.fillna(50), d_percent.fillna(50)

def add_enhanced_features(df):
    """Add comprehensive technical analysis features"""
    print("Computing enhanced technical features...")
    
    # Basic price features
    df['ret1'] = df['close'].pct_change(1)
    df['ret3'] = df['close'].pct_change(3)
    df['ret5'] = df['close'].pct_change(5)
    df['ret12'] = df['close'].pct_change(12)
    df['ret24'] = df['close'].pct_change(24)
    df['ret48'] = df['close'].pct_change(48)
    
    # Volume features
    if 'volume' in df.columns:
        df['volume_sma_20'] = df['volume'].rolling(20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma_20']
    else:
        df['volume_ratio'] = 1.0
    
    # Use ta-lib if available, otherwise manual calculations
    if HAS_TA:
        # RSI with multiple periods
        df['rsi_7'] = ta.momentum.RSIIndicator(df['close'], window=7).rsi()
        df['rsi_14'] = ta.momentum.RSIIndicator(df['close'], window=14).rsi()
        df['rsi_21'] = ta.momentum.RSIIndicator(df['close'], window=21).rsi()
        
        # MACD
        macd_indicator = ta.trend.MACD(df['close'])
        df['macd'] = macd_indicator.macd()
        df['macd_signal'] = macd_indicator.macd_signal()
        df['macd_histogram'] = macd_indicator.macd_diff()
        
        # Bollinger Bands
        bb_indicator = ta.volatility.BollingerBands(df['close'])
        df['bb_upper'] = bb_indicator.bollinger_hband()
        df['bb_lower'] = bb_indicator.bollinger_lband()
        df['bb_percent'] = bb_indicator.bollinger_pband()
        
        # Stochastic
        stoch_indicator = ta.momentum.StochasticOscillator(df['high'], df['low'], df['close'])
        df['stoch_k'] = stoch_indicator.stoch()
        df['stoch_d'] = stoch_indicator.stoch_signal()
        
    else:
        # Manual calculations
        df['rsi_7'] = calculate_rsi(df['close'], 7)
        df['rsi_14'] = calculate_rsi(df['close'], 14)
        df['rsi_21'] = calculate_rsi(df['close'], 21)
        
        df['macd'], df['macd_signal'], df['macd_histogram'] = calculate_macd(df['close'])
        df['bb_upper'], df['bb_lower'], df['bb_percent'] = calculate_bollinger_bands(df['close'])
        df['stoch_k'], df['stoch_d'] = calculate_stochastic(df['high'], df['low'], df['close'])
    
    # Additional derived features
    df['price_position'] = (df['close'] - df['close'].rolling(20).min()) / (df['close'].rolling(20).max() - df['close'].rolling(20).min() + 1e-8)
    df['volatility'] = df['ret1'].rolling(20).std()
    df['momentum'] = df['close'] / df['close'].shift(10) - 1
    
    # Clean infinite and missing values
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.fillna(method='ffill').fillna(method='bfill')
    
    print(f"Enhanced features computed, {len(df)} rows after cleaning")
    return df

def load_and_prepare_data(csv_path, symbol=None, target_ret='ret5'):
    """Load CSV data and prepare features"""
    print(f"Loading data from: {csv_path}")
    
    df = pd.read_csv(csv_path)
    print(f"Data loaded: {len(df)} rows")
    
    # Handle datetime column
    date_columns = ['date', 'timestamp', 'datetime', 'time']
    date_col = None
    for col in date_columns:
        if col in df.columns:
            date_col = col
            break
    
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.set_index(date_col).sort_index()
    
    # Filter by symbol if specified
    if symbol and 'symbol' in df.columns:
        initial_len = len(df)
        df = df[df['symbol'] == symbol].copy()
        print(f"Filtered to symbol '{symbol}': {len(df)} rows (was {initial_len})")
    
    # Ensure required columns
    required_cols = ['open', 'high', 'low', 'close']
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")
    
    # Add enhanced features
    df = add_enhanced_features(df)
    
    # Create target variable
    df[f'{target_ret}_target'] = df[target_ret].shift(-5)  # 5-step ahead
    
    # Remove rows with missing target
    df = df.dropna(subset=[f'{target_ret}_target'])
    
    return df

def create_sequences(data, target_col, look_back=180, target_col_name=None):
    """Create sequences for LSTM training"""
    if target_col_name is None:
        target_col_name = f"{target_col}_target"
    
    # Feature columns (exclude target and future data)
    exclude_cols = [target_col_name, 'ret5_target', 'ret12_target', 'ret24_target']
    feature_cols = [col for col in data.columns if col not in exclude_cols and not col.endswith('_target')]
    
    X, y = [], []
    for i in range(look_back, len(data)):
        X.append(data[feature_cols].iloc[i-look_back:i].values)
        y.append(data[target_col_name].iloc[i])
    
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), feature_cols

def build_advanced_lstm_model(input_shape, lstm_units=[128, 128, 64], dropout_rate=0.3, learning_rate=0.001):
    """Build advanced LSTM architecture"""
    model = Sequential([
        LSTM(lstm_units[0], return_sequences=True, input_shape=input_shape),
        Dropout(dropout_rate),
        BatchNormalization(),
        
        LSTM(lstm_units[1], return_sequences=True),
        Dropout(dropout_rate),
        BatchNormalization(),
        
        LSTM(lstm_units[2]),
        Dropout(dropout_rate),
        
        Dense(32, activation='relu'),
        Dense(1, activation='linear')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='mse',
        metrics=['mae']
    )
    
    return model

def train_lstm_model(X_train, y_train, X_val, y_val, input_shape, epochs=100, batch_size=64):
    """Train LSTM model with callbacks"""
    print("Starting training...")
    
    model = build_advanced_lstm_model(input_shape)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=1e-6)
    ]
    
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=1,
        shuffle=False  # Important for time series
    )
    
    return model, history

def evaluate_model(model, X_test, y_test, scaler_target=None):
    """Evaluate model and calculate metrics"""
    print("Computing metrics...")
    
    # Make predictions
    y_pred = model.predict(X_test, verbose=0)
    
    # Inverse transform if scaler provided
    if scaler_target:
        y_test_orig = scaler_target.inverse_transform(y_test.reshape(-1, 1)).flatten()
        y_pred_orig = scaler_target.inverse_transform(y_pred.flatten().reshape(-1, 1)).flatten()
    else:
        y_test_orig = y_test
        y_pred_orig = y_pred.flatten()
    
    # Calculate metrics
    mae = mean_absolute_error(y_test_orig, y_pred_orig)
    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mape_score = mape(y_test_orig, y_pred_orig)
    direction_acc = direction_accuracy(y_test_orig, y_pred_orig)
    
    # Correlation
    correlation, _ = pearsonr(y_test_orig, y_pred_orig)
    
    return {
        'mae': mae,
        'rmse': rmse,
        'mape': mape_score,
        'direction_accuracy': direction_acc,
        'correlation': correlation,
        'y_true': y_test_orig,
        'y_pred': y_pred_orig
    }

def save_results(model, history, metrics, feature_cols, scaler_features, scaler_target, config, output_dir):
    """Save all results and artifacts"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model.save(output_dir / "model.keras")
    
    # Save scalers
    with open(output_dir / "scaler_features.pkl", 'wb') as f:
        pickle.dump(scaler_features, f)
    with open(output_dir / "scaler_target.pkl", 'wb') as f:
        pickle.dump(scaler_target, f)
    
    # Save configuration
    config_data = {
        'config': config,
        'feature_columns': feature_cols,
        'metrics': {
            'mae': float(metrics['mae']),
            'rmse': float(metrics['rmse']),
            'mape': float(metrics['mape']),
            'direction_accuracy': float(metrics['direction_accuracy']),
            'correlation': float(metrics['correlation'])
        }
    }
    
    with open(output_dir / "config.json", 'w') as f:
        json.dump(config_data, f, indent=2)
    
    # Create plots
    create_plots(history, metrics, output_dir)
    
    print(f"Results saved to: {output_dir.resolve()}")

def create_plots(history, metrics, output_dir):
    """Create training and evaluation plots"""
    # Training history
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 3, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training History - Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(2, 3, 2)
    plt.plot(history.history['mae'], label='Training MAE')
    plt.plot(history.history['val_mae'], label='Validation MAE')
    plt.title('Training History - MAE')
    plt.xlabel('Epoch')
    plt.ylabel('MAE')
    plt.legend()
    plt.grid(True)
    
    # Predictions vs actual
    plt.subplot(2, 3, 3)
    y_true = metrics['y_true']
    y_pred = metrics['y_pred']
    plt.scatter(y_true, y_pred, alpha=0.5)
    plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', lw=2)
    plt.xlabel('Actual Returns')
    plt.ylabel('Predicted Returns')
    plt.title(f'Predictions vs Actual\nCorrelation: {metrics["correlation"]:.3f}')
    plt.grid(True)
    
    # Time series comparison (last 500 points)
    plt.subplot(2, 3, 4)
    n_show = min(500, len(y_true))
    plt.plot(y_true[-n_show:], label='Actual', alpha=0.7)
    plt.plot(y_pred[-n_show:], label='Predicted', alpha=0.7)
    plt.title('Time Series Comparison (Last 500 points)')
    plt.xlabel('Time')
    plt.ylabel('Returns')
    plt.legend()
    plt.grid(True)
    
    # Residuals
    plt.subplot(2, 3, 5)
    residuals = y_true - y_pred
    plt.hist(residuals, bins=50, alpha=0.7, edgecolor='black')
    plt.title('Residuals Distribution')
    plt.xlabel('Residuals')
    plt.ylabel('Frequency')
    plt.grid(True)
    
    # Direction accuracy
    plt.subplot(2, 3, 6)
    signs_true = np.sign(y_true)
    signs_pred = np.sign(y_pred)
    correct = (signs_true == signs_pred)
    
    categories = ['Incorrect', 'Correct']
    counts = [np.sum(~correct), np.sum(correct)]
    colors = ['red', 'green']
    
    plt.bar(categories, counts, color=colors, alpha=0.7)
    plt.title(f'Direction Accuracy: {metrics["direction_accuracy"]:.1f}%')
    plt.ylabel('Count')
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_results.png", dpi=150, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Advanced LSTM for Bitcoin price prediction")
    parser.add_argument('--csv', required=True, help='Path to CSV file')
    parser.add_argument('--symbol', default='BTC/USD', help='Symbol to filter (default: BTC/USD)')
    parser.add_argument('--target', default='ret5', help='Target return column (default: ret5)')
    parser.add_argument('--look_back', type=int, default=180, help='LSTM look-back window (default: 180)')
    parser.add_argument('--epochs', type=int, default=100, help='Training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size (default: 64)')
    parser.add_argument('--train_split', type=float, default=0.7, help='Training split ratio (default: 0.7)')
    parser.add_argument('--val_split', type=float, default=0.15, help='Validation split ratio (default: 0.15)')
    parser.add_argument('--output', default='outputs_lstm_enhanced', help='Output directory')
    
    args = parser.parse_args()
    
    # Configuration
    config = {
        'csv_path': args.csv,
        'symbol': args.symbol,
        'target': args.target,
        'look_back': args.look_back,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'train_split': args.train_split,
        'val_split': args.val_split,
        'timestamp': datetime.now().isoformat()
    }
    
    print("LSTM Enhanced Training - Multi-horizon Bitcoin Prediction")
    print("=" * 60)
    
    # Load and prepare data
    df = load_and_prepare_data(args.csv, args.symbol, args.target)
    
    # Create sequences
    X, y, feature_cols = create_sequences(df, args.target, args.look_back)
    
    # Split data temporally
    n_train = int(len(X) * args.train_split)
    n_val = int(len(X) * args.val_split)
    
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]
    
    print(f"Data splits - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Normalize features
    print("Robust normalization of data...")
    scaler_features = RobustScaler()
    scaler_target = RobustScaler()
    
    # Fit scalers on training data only
    X_train_scaled = scaler_features.fit_transform(X_train.reshape(-1, X_train.shape[-1])).reshape(X_train.shape)
    X_val_scaled = scaler_features.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    X_test_scaled = scaler_features.transform(X_test.reshape(-1, X_test.shape[-1])).reshape(X_test.shape)
    
    y_train_scaled = scaler_target.fit_transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = scaler_target.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = scaler_target.transform(y_test.reshape(-1, 1)).flatten()
    
    # Train model
    input_shape = (X_train_scaled.shape[1], X_train_scaled.shape[2])
    model, history = train_lstm_model(
        X_train_scaled, y_train_scaled,
        X_val_scaled, y_val_scaled,
        input_shape, args.epochs, args.batch_size
    )
    
    # Evaluate model
    metrics = evaluate_model(model, X_test_scaled, y_test_scaled, scaler_target)
    
    # Print results
    print("\nFINAL RESULTS - LSTM MULTI-HORIZON MODEL")
    print("=" * 50)
    print(f"MAE: {metrics['mae']:.6f}")
    print(f"RMSE: {metrics['rmse']:.6f}")
    print(f"MAPE: {metrics['mape']:.2f}%")
    print(f"Direction Accuracy: {metrics['direction_accuracy']:.1f}%")
    print(f"Correlation: {metrics['correlation']:.3f}")
    
    # Check success criteria
    success_criteria = []
    success_count = 0
    
    # Baseline comparison (simple approach)
    baseline_mae = np.std(y_test) * 0.8  # Rough baseline
    if metrics['mae'] < baseline_mae:
        success_criteria.append("MAE < baseline")
        success_count += 1
    
    baseline_rmse = np.std(y_test)
    if metrics['rmse'] < baseline_rmse:
        success_criteria.append("RMSE < baseline")
        success_count += 1
    
    if metrics['direction_accuracy'] >= 55.0:
        success_criteria.append(f"Direction = {metrics['direction_accuracy']:.1f}% >= 55%")
        success_count += 1
    
    if metrics['correlation'] >= 0.2:
        success_criteria.append(f"Correlation = {metrics['correlation']:.3f} >= 0.2")
        success_count += 1
    
    print(f"\nSUCCESS CRITERIA ({success_count}/4):")
    for criterion in success_criteria:
        print(f"  ✓ {criterion}")
    
    if success_count < 3:
        print("\nWarning: Model needs improvement - criteria not met.")
    else:
        print("\nModel performance acceptable!")
    
    # Save results
    print("Generating improved charts...")
    save_results(model, history, metrics, feature_cols, scaler_features, scaler_target, config, args.output)
    
    print(f"\nCOMPLETE - Outputs saved to: {Path(args.output).resolve()}")

if __name__ == "__main__":
    main()