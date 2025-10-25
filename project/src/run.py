"""
Main CLI - Simple command interface for the MVP.
Clear commands, minimal complexity.
"""

import argparse
import logging
from pathlib import Path

# Import our modules
from . import prep
from . import infer_lstm
from . import strategy_thresholds
from . import dqn_custom

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def cmd_prep(args):
    """Data preparation command."""
    prep.main(args.csv, args.symbol, args.output_dir)


def cmd_infer(args):
    """LSTM inference command."""
    infer_lstm.main(args.data, args.model_dir, args.output_dir)


def cmd_strategy(args):
    """Threshold strategy command."""
    strategy_thresholds.main(args.signals, args.k, args.fee_bps, args.output_dir)


def cmd_dqn_train(args):
    """DQN training command."""
    # Find latest signals file
    signals_path = _find_latest_signals(args.input_dir)
    dqn_custom.train_dqn(signals_path, args.episodes)


def cmd_dqn_eval(args):
    """DQN evaluation command."""
    # Find latest signals file
    signals_path = _find_latest_signals(args.input_dir)
    dqn_custom.evaluate_dqn(signals_path, args.model)


def _find_latest_signals(input_dir):
    """Find the most recent signals file."""
    runs_dir = Path(input_dir)
    if not runs_dir.exists():
        raise FileNotFoundError(f"Input directory {input_dir} not found")
    
    signal_files = list(runs_dir.glob("*/signals.parquet"))
    if not signal_files:
        raise FileNotFoundError(f"No signals.parquet files found in {input_dir}")
    
    # Return the most recent one
    latest = max(signal_files, key=lambda x: x.stat().st_mtime)
    logger.info(f"Using signals from: {latest}")
    return str(latest)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Crypto Trading MVP - Simple Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m src.run prep --csv data/raw/market_15m.csv --symbol "BTC/USD"
  python -m src.run infer
  python -m src.run strategy --k 0.5 --fee_bps 4
  python -m src.run dqn-train --episodes 1000
  python -m src.run dqn-eval --model models/dqn/policy.keras
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # prep command
    prep_parser = subparsers.add_parser('prep', help='Prepare and clean market data')
    prep_parser.add_argument('--csv', required=True, help='Input CSV file path')
    prep_parser.add_argument('--symbol', default='BTC/USD', help='Symbol to filter (default: BTC/USD)')
    prep_parser.add_argument('--output_dir', default='data/curated', help='Output directory')
    prep_parser.set_defaults(func=cmd_prep)
    
    # infer command
    infer_parser = subparsers.add_parser('infer', help='Generate LSTM signals')
    infer_parser.add_argument('--data', default='data/curated/cur_15m.parquet', help='Curated data path')
    infer_parser.add_argument('--model_dir', default='models/lstm', help='Model directory')
    infer_parser.add_argument('--output_dir', help='Output directory (auto-generated if not specified)')
    infer_parser.set_defaults(func=cmd_infer)
    
    # strategy command
    strategy_parser = subparsers.add_parser('strategy', help='Run threshold trading strategy')
    strategy_parser.add_argument('--signals', help='Signals parquet file (auto-detected if not specified)')
    strategy_parser.add_argument('--k', type=float, default=0.5, help='Threshold multiplier (default: 0.5)')
    strategy_parser.add_argument('--fee_bps', type=float, default=4.0, help='Trading fees in basis points (default: 4.0)')
    strategy_parser.add_argument('--output_dir', help='Output directory (auto-generated if not specified)')
    strategy_parser.set_defaults(func=cmd_strategy)
    
    # dqn-train command
    dqn_train_parser = subparsers.add_parser('dqn-train', help='Train custom DQN agent')
    dqn_train_parser.add_argument('--episodes', type=int, default=500, help='Number of training episodes (default: 500)')
    dqn_train_parser.add_argument('--input_dir', default='runtime/runs', help='Directory to find signals (default: runtime/runs)')
    dqn_train_parser.set_defaults(func=cmd_dqn_train)
    
    # dqn-eval command
    dqn_eval_parser = subparsers.add_parser('dqn-eval', help='Evaluate trained DQN agent')
    dqn_eval_parser.add_argument('--model', default='models/dqn/policy.keras', help='Path to trained DQN model')
    dqn_eval_parser.add_argument('--input_dir', default='runtime/runs', help='Directory to find signals (default: runtime/runs)')
    dqn_eval_parser.set_defaults(func=cmd_dqn_eval)
    
    # Parse and execute
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    try:
        logger.info(f"Executing command: {args.command}")
        args.func(args)
        logger.info(f"Command {args.command} completed successfully")
    except Exception as e:
        logger.error(f"Command {args.command} failed: {e}")
        raise


if __name__ == "__main__":
    main()