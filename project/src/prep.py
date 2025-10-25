"""
Data preparation - Clean and validate market data.
Simple, clear, no feature engineering here.
"""

import pandas as pd
import numpy as np
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def load_and_clean_market_data(csv_path: str, symbol: str) -> pd.DataFrame:
    """
    Load and clean market data from CSV.
    
    Expected columns: timestamp|date, symbol, open, high, low, close, volume
    Returns: Clean DataFrame with UTC datetime index, 15m frequency
    """
    logger.info(f"Loading market data from {csv_path}")
    
    # Load CSV
    df = pd.read_csv(csv_path)
    logger.info(f"Loaded {len(df)} rows")
    
    # Identify datetime column
    date_cols = ['date', 'timestamp', 'datetime']
    date_col = None
    for col in date_cols:
        if col in df.columns:
            date_col = col
            break
    
    if date_col is None:
        raise ValueError(f"No datetime column found. Expected one of: {date_cols}")
    
    # Convert to datetime and set as index
    df[date_col] = pd.to_datetime(df[date_col], utc=True)
    df = df.set_index(date_col).sort_index()
    
    # Filter by symbol if provided
    if 'symbol' in df.columns and symbol:
        initial_len = len(df)
        df = df[df['symbol'] == symbol].copy()
        logger.info(f"Filtered to symbol '{symbol}': {len(df)} rows (was {initial_len})")
    
    # Validate required columns
    required_cols = ['open', 'high', 'low', 'close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    # Basic data quality checks
    logger.info("Validating data quality...")
    
    # 1. Remove invalid OHLC relationships
    initial_len = len(df)
    valid_ohlc = (
        (df['low'] <= df['high']) &
        (df['low'] <= df['open']) &
        (df['low'] <= df['close']) &
        (df['high'] >= df['open']) &
        (df['high'] >= df['close']) &
        (df['open'] > 0) &
        (df['high'] > 0) &
        (df['low'] > 0) &
        (df['close'] > 0)
    )
    df = df[valid_ohlc].copy()
    removed = initial_len - len(df)
    if removed > 0:
        logger.warning(f"Removed {removed} rows with invalid OHLC data")
    
    # 2. Handle volume (make it non-negative)
    vol_cols = [col for col in df.columns if 'volume' in col.lower() or 'vol' in col.lower()]
    for col in vol_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        df[col] = df[col].clip(lower=0)
    
    # 3. Remove duplicates
    df = df[~df.index.duplicated(keep='first')]
    
    # 4. Check frequency (should be ~15 minutes)
    if len(df) > 1:
        time_diff = df.index.to_series().diff().median()
        freq_minutes = time_diff.total_seconds() / 60
        logger.info(f"Detected frequency: ~{freq_minutes:.1f} minutes")
        
        if abs(freq_minutes - 15) > 2:  # Allow some tolerance
            logger.warning(f"Expected 15-minute frequency, got {freq_minutes:.1f} minutes")
    
    logger.info(f"Data cleaned: {len(df)} rows")
    logger.info(f"Date range: {df.index[0]} to {df.index[-1]}")
    logger.info(f"Columns: {list(df.columns)}")
    
    return df


def save_curated_data(df: pd.DataFrame, output_path: str) -> None:
    """Save cleaned data to parquet."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_parquet(output_path)
    logger.info(f"Saved curated data: {output_path}")
    logger.info(f"Shape: {df.shape}")


def main(csv_path: str, symbol: str = "BTC/USD", output_dir: str = "data/curated"):
    """Main data preparation pipeline."""
    logger.info("=== Data Preparation ===")
    
    # Load and clean
    df_clean = load_and_clean_market_data(csv_path, symbol)
    
    # Save
    output_path = Path(output_dir) / "cur_15m.parquet"
    save_curated_data(df_clean, output_path)
    
    logger.info("=== Data Preparation Complete ===")
    return df_clean


if __name__ == "__main__":
    import argparse
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description="Prepare market data")
    parser.add_argument("--csv", required=True, help="Input CSV file")
    parser.add_argument("--symbol", default="BTC/USD", help="Symbol to filter")
    parser.add_argument("--output_dir", default="data/curated", help="Output directory")
    
    args = parser.parse_args()
    main(args.csv, args.symbol, args.output_dir)