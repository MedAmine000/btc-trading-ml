"""
LSTM Inference - Generate signals from trained model.
Uses exact config and scalers from training.
"""

import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def load_model_config(model_dir: str) -> dict:
    """Load model configuration."""
    config_path = Path(model_dir) / "config.json"
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    logger.info(f"Model config loaded:")
    logger.info(f"  Features: {len(config.get('features', []))}")
    logger.info(f"  Look back: {config.get('look_back', 'N/A')}")
    logger.info(f"  Target: {config.get('target', 'N/A')}")
    
    return config


def build_features_for_lstm(df: pd.DataFrame, expected_features: list) -> pd.DataFrame:
    """
    Build the exact features expected by the LSTM model.
    Respects the exact order from config.
    """
    logger.info(f"Building {len(expected_features)} features for LSTM")
    
    df_feat = df.copy()
    
    # Basic returns
    df_feat['ret1'] = np.log(df_feat['close'] / df_feat['close'].shift(1))
    df_feat['ret5'] = np.log(df_feat['close'] / df_feat['close'].shift(5))
    
    # Moving averages
    df_feat['ma_10'] = df_feat['close'].rolling(10).mean()
    df_feat['ma_50'] = df_feat['close'].rolling(50).mean()
    df_feat['ema_20'] = df_feat['close'].ewm(span=20).mean()
    
    # RSI (simple implementation)
    delta = df_feat['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / (loss + 1e-8)
    df_feat['rsi_14'] = 100 - (100 / (1 + rs))
    
    # Volatility
    df_feat['volatility'] = df_feat['ret1'].rolling(30).std()
    df_feat['volatility_5'] = df_feat['ret1'].rolling(5).std()
    
    # ATR (Average True Range)
    high_low = df_feat['high'] - df_feat['low']
    high_close = np.abs(df_feat['high'] - df_feat['close'].shift())
    low_close = np.abs(df_feat['low'] - df_feat['close'].shift())
    true_range = np.maximum(high_low, np.maximum(high_close, low_close))
    df_feat['atr_14'] = true_range.rolling(14).mean()
    
    # Rate of Change
    df_feat['roc_10'] = ((df_feat['close'] - df_feat['close'].shift(10)) / 
                        (df_feat['close'].shift(10) + 1e-8)) * 100
    
    # Bollinger %B
    bb_middle = df_feat['close'].rolling(20).mean()
    bb_std = df_feat['close'].rolling(20).std()
    bb_upper = bb_middle + (bb_std * 2)
    bb_lower = bb_middle - (bb_std * 2)
    df_feat['pct_b'] = (df_feat['close'] - bb_lower) / (bb_upper - bb_lower + 1e-8)
    
    # Position in bar
    df_feat['position_in_bar'] = ((df_feat['close'] - df_feat['low']) / 
                                 (df_feat['high'] - df_feat['low'] + 1e-8))
    
    # Additional features
    df_feat['price_momentum'] = df_feat['close'].pct_change(5)
    df_feat['ma_ratio'] = df_feat['ma_10'] / (df_feat['ma_50'] + 1e-8)
    df_feat['ema_distance'] = (df_feat['close'] - df_feat['ema_20']) / (df_feat['ema_20'] + 1e-8)
    
    # Volume features
    vol_cols = [col for col in df_feat.columns if 'volume' in col.lower() or 'vol' in col.lower()]
    if vol_cols:
        vol_col = vol_cols[0]
        df_feat['vol_log'] = np.log(df_feat[vol_col] + 1)
        df_feat['vol_ma'] = df_feat[vol_col].rolling(20).mean()
        df_feat['vol_ratio'] = df_feat[vol_col] / (df_feat['vol_ma'] + 1e-8)
    else:
        # Create dummy volume features if missing
        df_feat['Volume BTC'] = 100.0  # Dummy
        df_feat['Volume USD'] = 1000000.0  # Dummy
        df_feat['vol_log'] = np.log(101)
        df_feat['vol_ma'] = 100.0
        df_feat['vol_ratio'] = 1.0
    
    # Clean infinite values
    df_feat = df_feat.replace([np.inf, -np.inf], np.nan)
    df_feat = df_feat.fillna(method='ffill').fillna(method='bfill').fillna(0)
    
    # Keep only expected features in exact order
    available_features = [f for f in expected_features if f in df_feat.columns]
    missing_features = [f for f in expected_features if f not in df_feat.columns]
    
    if missing_features:
        logger.warning(f"Missing features: {missing_features}")
        # Fill missing with zeros
        for feat in missing_features:
            df_feat[feat] = 0.0
    
    logger.info(f"Features built successfully")
    return df_feat[expected_features]


def load_lstm_artifacts(model_dir: str) -> tuple:
    """Load LSTM model and scalers."""
    model_dir = Path(model_dir)
    
    # Load model - TF 2.10.1 should handle batch_shape correctly
    model_path = model_dir / "model.keras"
    logger.info(f"Loading model from: {model_path}")
    
    try:
        model = tf.keras.models.load_model(str(model_path))
        logger.info(f"Model loaded successfully: {model.count_params()} parameters")
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    # Load feature scaler
    feat_scaler_path = model_dir / "scaler_features.pkl"
    feat_scaler = joblib.load(feat_scaler_path)
    logger.info(f"Feature scaler loaded: {type(feat_scaler).__name__}")
    
    # Load target scaler (handle different names)
    target_scaler_names = ["y_scaler.pkl", "ret5_scaler.pkl", "scaler_target.pkl"]
    target_scaler = None
    
    for name in target_scaler_names:
        path = model_dir / name
        if path.exists():
            target_scaler = joblib.load(path)
            logger.info(f"Target scaler loaded: {name}")
            break
    
    if target_scaler is None:
        raise FileNotFoundError(f"No target scaler found. Tried: {target_scaler_names}")
    
    return model, feat_scaler, target_scaler


def generate_lstm_signals(df_features: pd.DataFrame, model, feat_scaler, target_scaler, 
                         look_back: int, target_name: str) -> pd.DataFrame:
    """Generate LSTM predictions with sliding window."""
    logger.info(f"Generating LSTM signals with look_back={look_back}")
    
    # Scale features
    X_scaled = feat_scaler.transform(df_features.values)
    
    signals = []
    
    # Generate predictions with sliding window
    for i in range(look_back, len(X_scaled)):
        # Create window
        window = X_scaled[i-look_back:i].reshape(1, look_back, -1)
        
        # Predict
        pred_std = model.predict(window, verbose=0)[0, 0]
        
        # Inverse transform
        pred_actual = target_scaler.inverse_transform([[pred_std]])[0, 0]
        
        # Calculate derived values
        intensity = abs(pred_actual)
        current_close = df_features.iloc[i]['close']
        
        # Predict next close (convert % return to price change)
        if target_name.startswith('ret'):
            ret_decimal = pred_actual / 100.0  # Convert % to decimal
            close_hat_next = current_close * np.exp(ret_decimal)
        else:
            close_hat_next = pred_actual
        
        signals.append({
            'timestamp': df_features.index[i],
            'symbol': 'BTC/USD',  # Default
            'close': current_close,
            f'{target_name}_hat': pred_actual,
            'intensity': intensity,
            'close_hat_next': close_hat_next
        })
    
    signals_df = pd.DataFrame(signals)
    signals_df = signals_df.set_index('timestamp')
    
    logger.info(f"Generated {len(signals_df)} signals")
    logger.info(f"Signal range: {signals_df.iloc[:, 2].min():.3f} to {signals_df.iloc[:, 2].max():.3f}")
    
    return signals_df


def main(curated_data_path: str = "data/curated/cur_15m.parquet", 
         model_dir: str = "models/lstm",
         output_dir: str = None) -> pd.DataFrame:
    """Main LSTM inference pipeline."""
    logger.info("=== LSTM Inference ===")
    
    # Setup output directory
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"runtime/runs/infer_{timestamp}"
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load config
    config = load_model_config(model_dir)
    expected_features = config['features']
    look_back = config['look_back']
    target_name = config.get('target', 'ret5')
    
    # Load curated data
    logger.info(f"Loading curated data from {curated_data_path}")
    df_curated = pd.read_parquet(curated_data_path)
    logger.info(f"Loaded {len(df_curated)} rows")
    
    # Build features
    df_features = build_features_for_lstm(df_curated, expected_features)
    
    # Load LSTM artifacts
    model, feat_scaler, target_scaler = load_lstm_artifacts(model_dir)
    
    # Generate signals
    signals_df = generate_lstm_signals(
        df_features, model, feat_scaler, target_scaler, look_back, target_name
    )
    
    # Save signals
    signals_path = output_path / "signals.parquet"
    signals_df.to_parquet(signals_path)
    logger.info(f"Signals saved: {signals_path}")
    
    # Save metadata
    metadata = {
        'model_dir': model_dir,
        'total_signals': len(signals_df),
        'target': target_name,
        'look_back': look_back,
        'date_range': {
            'start': signals_df.index[0].isoformat(),
            'end': signals_df.index[-1].isoformat()
        },
        'signal_stats': {
            'mean': float(signals_df.iloc[:, 2].mean()),
            'std': float(signals_df.iloc[:, 2].std()),
            'min': float(signals_df.iloc[:, 2].min()),
            'max': float(signals_df.iloc[:, 2].max())
        }
    }
    
    with open(output_path / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("=== LSTM Inference Complete ===")
    return signals_df


if __name__ == "__main__":
    import argparse
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description="LSTM inference")
    parser.add_argument("--data", default="data/curated/cur_15m.parquet", help="Curated data path")
    parser.add_argument("--model_dir", default="models/lstm", help="Model directory")
    parser.add_argument("--output_dir", help="Output directory")
    
    args = parser.parse_args()
    main(args.data, args.model_dir, args.output_dir)