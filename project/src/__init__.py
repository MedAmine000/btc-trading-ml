"""
Crypto Trading MVP - Source Package

Simple, clean, and executable crypto trading pipeline using LSTM signals.

Modules:
- prep: Data preparation and cleaning
- infer_lstm: LSTM signal generation
- strategy_thresholds: Threshold trading strategy  
- run: CLI interface
- dashboard: Streamlit visualization
"""

__version__ = "1.0.0"
__author__ = "Crypto Trading MVP"
__description__ = "Simple LSTM Trading Pipeline"

# Core modules available
__all__ = [
    'prep',
    'infer_lstm', 
    'strategy_thresholds',
    'run',
    'dashboard'
]