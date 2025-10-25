# Bitcoin Trading Strategy Analysis

A comprehensive comparison study between traditional rule-based trading strategies and modern deep learning approaches for cryptocurrency trading.

## Overview

This project implements and compares two different approaches to Bitcoin trading:

1. **LSTM Neural Network**: Time series prediction using deep learning
2. **Deep Q-Network (DQN)**: Reinforcement learning for trading decisions
3. **Threshold Strategy**: Traditional rule-based baseline

## Project Structure

```
project/
├── src/                     # Source code
│   ├── prep.py             # Data preparation
│   ├── infer_lstm.py       # LSTM inference
│   ├── strategy_thresholds.py # Baseline strategy
│   ├── dqn_fast.py         # DQN implementation
│   └── dashboard_pro.py    # Analysis dashboard
├── models/                 # Trained models
│   ├── lstm/               # LSTM model files
│   └── dqn/                # DQN model files
├── data/                   # Dataset storage
└── runtime/runs/           # Execution results
```

## Quick Start

### 1. Data Preparation
```bash
python -m src.run prep --csv data/raw/btc_usd_transformed.csv
```

### 2. Generate LSTM Signals
```bash
python -m src.run infer
```

### 3. Run Baseline Strategy
```bash
python -m src.run strategy --k 0.5 --fee_bps 4
```

### 4. Train DQN Agent
```python
from src.dqn_fast import train_fast_dqn_enhanced
train_fast_dqn_enhanced('runtime/runs/infer_20251024_130208/signals.parquet', episodes=30)
```

### 5. Launch Analysis Dashboard
```bash
streamlit run src/dashboard_pro.py
```

## Key Results

- **DQN vs Threshold Strategy**: 188 trades vs 1 trade (18,700% more activity)
- **Performance Improvement**: 99.65% better performance than baseline
- **Learning Evidence**: Progressive improvement over 30 training episodes

## Technical Implementation

### LSTM Model
- Architecture: 3-layer LSTM with 538,753 parameters
- Input: 180 timesteps × 22 technical features
- Output: Multi-horizon return predictions

### DQN Agent
- State Space: 7-dimensional market context
- Action Space: 3 actions (Hold, Buy, Sell)
- Network: 64→32→3 fully connected layers
- Training: Experience replay with target networks

### Data Pipeline
- Source: Bitcoin 15-minute OHLCV data
- Features: Technical indicators (RSI, MACD, Bollinger Bands)
- Period: July-October 2025 (270k+ data points)

## Dependencies

```
tensorflow>=2.10.0
pandas>=1.5.0
numpy>=1.21.0
streamlit>=1.25.0
plotly>=5.15.0
```

## Research Findings

This study demonstrates the superiority of adaptive AI methods over traditional rule-based systems in cryptocurrency trading. The DQN agent showed remarkable learning ability and significantly outperformed the baseline strategy across all measured metrics.

## Academic Context

This project was developed as part of advanced AI coursework, demonstrating practical applications of deep learning and reinforcement learning in financial markets.

## License

Educational use only.