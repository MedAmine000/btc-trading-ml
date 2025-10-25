"""
Threshold Strategy - Simple signal-based trading.
Clear rules, simple execution, visual results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import logging
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


def load_signals(signals_path: str) -> pd.DataFrame:
    """Load LSTM signals from parquet."""
    df = pd.read_parquet(signals_path)
    logger.info(f"Loaded {len(df)} signals from {signals_path}")
    
    # Find signal column
    signal_cols = [col for col in df.columns if col.endswith('_hat')]
    if not signal_cols:
        raise ValueError("No signal column found (expected *_hat)")
    
    signal_col = signal_cols[0]
    logger.info(f"Using signal column: {signal_col}")
    
    return df, signal_col


def calculate_dynamic_threshold(signals: pd.Series, k: float = 0.5, window: int = 100) -> pd.Series:
    """
    Calculate dynamic threshold based on rolling volatility.
    threshold = k * rolling_std(signal)
    """
    signal_std = signals.rolling(window, min_periods=10).std()
    threshold = k * signal_std
    
    logger.info(f"Dynamic threshold: mean={threshold.mean():.3f}, std={threshold.std():.3f}")
    return threshold


def execute_threshold_strategy(df_signals: pd.DataFrame, signal_col: str, 
                             k: float = 0.5, fee_bps: float = 4.0) -> dict:
    """
    Execute threshold-based trading strategy.
    
    Rules:
    - BUY if signal > +threshold
    - SELL if signal < -threshold  
    - HOLD otherwise
    
    Returns: dict with trades, equity, and metrics
    """
    logger.info(f"Executing threshold strategy: k={k}, fee_bps={fee_bps}")
    
    signals = df_signals[signal_col].copy()
    prices = df_signals['close'].copy()
    
    # Calculate dynamic threshold
    threshold = calculate_dynamic_threshold(signals, k)
    
    # Initialize state
    position = 0  # 0=flat, 1=long
    entry_price = 0.0
    cash = 10000.0
    equity = []
    trades = []
    actions = []
    
    fee_rate = fee_bps / 10000.0  # Convert bps to decimal
    
    for i, (timestamp, row) in enumerate(df_signals.iterrows()):
        current_price = row['close']
        signal = row[signal_col]
        current_threshold = threshold.iloc[i] if not pd.isna(threshold.iloc[i]) else 0.5
        
        action = "HOLD"
        trade_cost = 0.0
        pnl = 0.0
        
        # Decision logic
        if signal > current_threshold and position == 0:
            # BUY signal and currently flat
            action = "BUY"
            position = 1
            entry_price = current_price
            trade_cost = current_price * fee_rate
            cash -= trade_cost
            
            trades.append({
                'timestamp': timestamp,
                'action': 'BUY',
                'price': current_price,
                'signal': signal,
                'threshold': current_threshold,
                'cost': trade_cost
            })
            
        elif signal < -current_threshold and position == 1:
            # SELL signal and currently long
            action = "SELL"
            pnl = current_price - entry_price
            trade_cost = current_price * fee_rate
            cash += pnl - trade_cost
            position = 0
            entry_price = 0.0
            
            trades.append({
                'timestamp': timestamp,
                'action': 'SELL',
                'price': current_price,
                'signal': signal,
                'threshold': current_threshold,
                'pnl': pnl,
                'cost': trade_cost
            })
        
        # Calculate current equity
        if position == 1:
            unrealized_pnl = current_price - entry_price
            current_equity = cash + unrealized_pnl
        else:
            current_equity = cash
        
        equity.append(current_equity)
        actions.append(action)
    
    # Create results
    results = {
        'equity': equity,
        'actions': actions,
        'trades': trades,
        'final_equity': equity[-1],
        'total_trades': len(trades),
        'position_at_end': position
    }
    
    logger.info(f"Strategy executed: {len(trades)} trades, final equity: {equity[-1]:.2f}")
    return results


# def calculate_performance_metrics(equity: list, trades: list) -> dict:
#     """Calculate simple performance metrics."""
#     equity_series = pd.Series(equity)
#     initial_value = equity[0]
#     final_value = equity[-1]
    
#     # Total return
#     total_return = (final_value - initial_value) / initial_value
    
#     # Daily returns (approximate)
#     returns = equity_series.pct_change().dropna()
    
#     # Simple Sharpe (no annualization)
#     sharpe_simple = returns.mean() / returns.std() if returns.std() > 0 else 0
    
#     # Max drawdown
#     running_max = equity_series.expanding().max()
#     drawdowns = (equity_series - running_max) / running_max
#     max_drawdown = drawdowns.min()
    
#     # Hit ratio
#     if trades:
#         profitable_trades = len([t for t in trades if t.get('pnl', 0) > 0])
#         hit_ratio = profitable_trades / len([t for t in trades if 'pnl' in t])
#     else:
#         hit_ratio = 0
    
#     metrics = {
#         'total_return': total_return,
#         'sharpe_simple': sharpe_simple,
#         'max_drawdown': max_drawdown,
#         'hit_ratio': hit_ratio,
#         'final_value': final_value,
#         'total_trades': len(trades),
#         'total_costs': sum(t.get('cost', 0) for t in trades)
#     }
    
#     logger.info(f"Performance: Return={total_return:.2%}, Sharpe={sharpe_simple:.2f}, "
#                f"MaxDD={max_drawdown:.2%}, Hit={hit_ratio:.2%}")
    
#     return metrics
def calculate_performance_metrics(equity: list, trades: list) -> dict:
    """Calculate trading performance metrics with safe division."""
    if len(equity) < 2:
        return {
            'total_return': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'hit_ratio': 0.0,
            'total_trades': 0,
            'profitable_trades': 0
        }
    
    initial_value = equity[0]
    final_value = equity[-1]
    
    # Safe calculations
    total_return = (final_value - initial_value) / initial_value if initial_value != 0 else 0.0
    
    # Returns
    returns = np.diff(equity) / np.array(equity[:-1])
    returns = returns[np.isfinite(returns)]  # Remove infinite values
    
    if len(returns) > 1:
        sharpe_ratio = np.mean(returns) / np.std(returns) if np.std(returns) != 0 else 0.0
    else:
        sharpe_ratio = 0.0
    
    # Drawdown
    running_max = np.maximum.accumulate(equity)
    drawdown = (np.array(equity) - running_max) / running_max
    max_drawdown = np.min(drawdown) if len(drawdown) > 0 else 0.0
    
    # Trade analysis - SAFE VERSION
    trades_with_pnl = [t for t in trades if 'pnl' in t]
    profitable_trades = len([t for t in trades_with_pnl if t.get('pnl', 0) > 0])
    
    # Safe hit ratio calculation
    hit_ratio = profitable_trades / len(trades_with_pnl) if len(trades_with_pnl) > 0 else 0.0
    
    logger.info(f"Metrics calculated: Return={total_return:.3f}, Sharpe={sharpe_ratio:.3f}, "
                f"MaxDD={max_drawdown:.3f}, HitRatio={hit_ratio:.3f}")
    
    return {
        'total_return': total_return,
        'sharpe_ratio': sharpe_ratio,
        'max_drawdown': max_drawdown,
        'hit_ratio': hit_ratio,
        'total_trades': len(trades_with_pnl),
        'profitable_trades': profitable_trades,
        'final_value': final_value,
        'initial_value': initial_value
    }

def create_visualizations(df_signals: pd.DataFrame, signal_col: str, results: dict, 
                         output_dir: Path) -> None:
    """Create the 3 required visualizations - SIMPLE & ROBUST VERSION."""
    logger.info("Creating visualizations...")
    
    # Clean approach: Use numeric index instead of timestamps
    df_clean = df_signals.copy()
    df_clean = df_clean.reset_index(drop=True)  # Reset to numeric index
    
    equity = results['equity']
    actions = results['actions']
    trades = results['trades']
    
    # Ensure all arrays have same length
    min_len = min(len(df_clean), len(equity), len(actions))
    df_clean = df_clean.iloc[:min_len]
    equity = equity[:min_len]
    actions = actions[:min_len]
    
    # 1. Price with actions - SIMPLE VERSION
    plt.figure(figsize=(15, 8))
    plt.plot(range(len(df_clean)), df_clean['close'], 'b-', alpha=0.7, label='Price')
    
    # Add trade markers using index positions
    buy_indices = []
    sell_indices = []
    buy_prices = []
    sell_prices = []
    
    for i, trade in enumerate(trades):
        if i < len(df_clean):  # Safety check
            if trade['action'] == 'BUY':
                buy_indices.append(i)
                buy_prices.append(trade['price'])
            elif trade['action'] == 'SELL':
                sell_indices.append(i)
                sell_prices.append(trade['price'])
    
    if buy_indices:
        plt.scatter(buy_indices, buy_prices, color='green', marker='^', s=100, 
                   label=f'BUY ({len(buy_indices)})', zorder=5)
    
    if sell_indices:
        plt.scatter(sell_indices, sell_prices, color='red', marker='v', s=100, 
                   label=f'SELL ({len(sell_indices)})', zorder=5)
    
    plt.title('Price with Trading Actions')
    plt.xlabel('Time Steps')
    plt.ylabel('Price ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'price_with_actions.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. Equity curve - SIMPLE VERSION
    plt.figure(figsize=(15, 6))
    plt.plot(range(len(equity)), equity, 'g-', linewidth=2, label='Equity')
    plt.axhline(y=equity[0], color='gray', linestyle='--', alpha=0.5, label='Initial Value')
    
    # Add final value annotation
    plt.axhline(y=equity[-1], color='red', linestyle='--', alpha=0.5, label=f'Final: ${equity[-1]:.2f}')
    
    plt.title('Portfolio Equity Curve')
    plt.xlabel('Time Steps')
    plt.ylabel('Portfolio Value ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / 'equity.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. Signal distribution - SIMPLE VERSION
    plt.figure(figsize=(15, 6))
    signals = df_clean[signal_col]
    
    # Sample signals for better visualization (take every 10th point if too many)
    if len(signals) > 1000:
        step = len(signals) // 1000
        plot_indices = range(0, len(signals), step)
        plot_signals = signals.iloc[plot_indices]
        plot_x = plot_indices
    else:
        plot_signals = signals
        plot_x = range(len(signals))
    
    # Color bars
    colors = ['red' if s < 0 else 'green' for s in plot_signals]
    
    plt.bar(plot_x, plot_signals, color=colors, alpha=0.6, width=max(1, len(plot_signals)//500))
    
    # Add threshold reference lines
    signal_mean = signals.mean()
    signal_std = signals.std()
    threshold_est = 0.5 * signal_std  # Estimated threshold
    
    plt.axhline(y=signal_mean + threshold_est, color='orange', linestyle='--', alpha=0.7, 
                label=f'Est. +Threshold ({signal_mean + threshold_est:.6f})')
    plt.axhline(y=signal_mean - threshold_est, color='orange', linestyle='--', alpha=0.7, 
                label=f'Est. -Threshold ({signal_mean - threshold_est:.6f})')
    plt.axhline(y=signal_mean, color='black', linestyle='-', alpha=0.5, label=f'Mean ({signal_mean:.6f})')
    
    plt.title(f'LSTM Signal Distribution ({signal_col})')
    plt.xlabel('Time Steps')
    plt.ylabel('Signal Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add statistics text
    stats_text = f'Mean: {signal_mean:.6f}\nStd: {signal_std:.6f}\nMin: {signals.min():.6f}\nMax: {signals.max():.6f}'
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, 
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'signal.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info("✅ All 3 visualizations saved successfully!")
    logger.info(f"   📊 price_with_actions.png - {len(buy_indices)} BUY, {len(sell_indices)} SELL markers")
    logger.info(f"   📈 equity.png - {len(equity)} points")
    logger.info(f"   📉 signal.png - {len(plot_signals)} signal bars")


def main(signals_path: str = None, k: float = 0.5, fee_bps: float = 4.0, 
         output_dir: str = None) -> dict:
    """Main threshold strategy pipeline."""
    logger.info("=== Threshold Strategy ===")
    
    # Find signals if not provided
    if signals_path is None:
        runs_dir = Path("runtime/runs")
        if runs_dir.exists():
            signal_dirs = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "signals.parquet").exists()]
            if signal_dirs:
                latest_dir = max(signal_dirs, key=lambda x: x.stat().st_mtime)
                signals_path = latest_dir / "signals.parquet"
            else:
                raise FileNotFoundError("No signals found. Run infer_lstm first.")
        else:
            raise FileNotFoundError("No runtime/runs directory found")
    
    # Setup output
    if output_dir is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = f"runtime/runs/thresh_{timestamp}"
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load signals
    df_signals, signal_col = load_signals(signals_path)
    
    # Execute strategy
    results = execute_threshold_strategy(df_signals, signal_col, k, fee_bps)
    
    # Calculate metrics
    metrics = calculate_performance_metrics(results['equity'], results['trades'])
    
    # Create visualizations
    create_visualizations(df_signals, signal_col, results, output_path)
    
    # Save results
    output_data = {
        'strategy': 'thresholds',
        'parameters': {'k': k, 'fee_bps': fee_bps},
        'metrics': metrics,
        'summary': {
            'total_trades': results['total_trades'],
            'final_equity': results['final_equity'],
            'position_at_end': results['position_at_end']
        },
        'execution_time': datetime.now().isoformat()
    }
    
    results_path = output_path / "thresholds_results.json"
    with open(results_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    logger.info(f"Results saved: {results_path}")
    logger.info("=== Threshold Strategy Complete ===")
    
    return output_data


if __name__ == "__main__":
    import argparse
    
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    parser = argparse.ArgumentParser(description="Threshold trading strategy")
    parser.add_argument("--signals", help="Signals parquet file")
    parser.add_argument("--k", type=float, default=0.5, help="Threshold multiplier")
    parser.add_argument("--fee_bps", type=float, default=4.0, help="Trading fees in basis points")
    parser.add_argument("--output_dir", help="Output directory")
    
    args = parser.parse_args()
    main(args.signals, args.k, args.fee_bps, args.output_dir)