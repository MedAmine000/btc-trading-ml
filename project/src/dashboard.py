"""
Enhanced dashboard - Streamlit interface for all strategy results.
Supports both Threshold Strategy and Custom DQN results.
"""

import streamlit as st
import pandas as pd
import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import numpy as np

# Page config
st.set_page_config(
    page_title="Crypto Trading MVP Dashboard",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Crypto Trading MVP Dashboard")
st.markdown("Comprehensive visualization of LSTM and DQN trading results")

# Find all available results
def find_all_results():
    """Find all available strategy results."""
    runtime_dir = Path("runtime/runs")
    if not runtime_dir.exists():
        return []
    
    results = []
    
    # Threshold Strategy results
    for strategy_dir in runtime_dir.glob("thresh_*"):
        if (strategy_dir / "thresholds_results.json").exists():
            results.append({
                'type': 'Threshold Strategy',
                'dir': strategy_dir,
                'name': strategy_dir.name,
                'timestamp': strategy_dir.stat().st_mtime
            })
    
    # DQN Fast results
    for dqn_dir in runtime_dir.glob("dqn_fast_*"):
        if (dqn_dir / "results.json").exists():
            results.append({
                'type': 'Custom DQN',
                'dir': dqn_dir,
                'name': dqn_dir.name,
                'timestamp': dqn_dir.stat().st_mtime
            })
    
    # Sort by timestamp (newest first)
    results.sort(key=lambda x: x['timestamp'], reverse=True)
    
    return results

# Load all results
all_results = find_all_results()

if not all_results:
    st.warning("🚫 No results found. Please run strategies first:")
    
    col1, col2 = st.columns(2)
    with col1:
        st.code("# LSTM Threshold Strategy\npython -m src.run strategy --k 0.5 --fee_bps 4")
    with col2:
        st.code("# Custom DQN Agent\npython -c \"from src.dqn_fast import train_fast_dqn; train_fast_dqn('runtime/runs/infer_20251024_130208/signals.parquet')\"")
    
    st.stop()

# Sidebar for navigation
st.sidebar.title("📊 Navigation")

# Strategy selector
strategy_options = [f"{r['type']} - {r['name']}" for r in all_results]
selected_idx = st.sidebar.selectbox("Select Results:", range(len(strategy_options)), 
                                   format_func=lambda i: strategy_options[i])

selected_result = all_results[selected_idx]
strategy_type = selected_result['type']
result_dir = selected_result['dir']

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Strategy:** {strategy_type}")
st.sidebar.markdown(f"**Run:** {selected_result['name']}")
st.sidebar.markdown(f"**Time:** {datetime.fromtimestamp(selected_result['timestamp']).strftime('%Y-%m-%d %H:%M')}")

# Load strategy-specific data
if strategy_type == 'Threshold Strategy':
    metrics_file = result_dir / "thresholds_results.json"
else:  # Custom DQN
    metrics_file = result_dir / "results.json"

# Load metrics
if not metrics_file.exists():
    st.error(f"Metrics file not found: {metrics_file}")
    st.stop()

with open(metrics_file, 'r') as f:
    results_data = json.load(f)

# Display key metrics
st.header(f"🎯 {strategy_type} Results")

if strategy_type == 'Threshold Strategy':
    # Threshold strategy metrics
    metrics = results_data.get('metrics', {})
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_return = metrics.get('total_return', 0) * 100
        st.metric("Total Return", f"{total_return:.1f}%", 
                 delta=f"{total_return:.1f}%")
    
    with col2:
        sharpe = metrics.get('sharpe_ratio', 0)
        st.metric("Sharpe Ratio", f"{sharpe:.3f}")
    
    with col3:
        max_dd = metrics.get('max_drawdown', 0) * 100
        st.metric("Max Drawdown", f"{max_dd:.1f}%", 
                 delta=f"{max_dd:.1f}%", delta_color="inverse")
    
    with col4:
        hit_ratio = metrics.get('hit_ratio', 0) * 100
        st.metric("Hit Ratio", f"{hit_ratio:.1f}%")

else:  # Custom DQN
    # DQN metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        final_reward = results_data.get('final_reward', 0)
        st.metric("Final Reward", f"{final_reward:.2f}")
    
    with col2:
        avg_reward = results_data.get('avg_reward', 0)
        st.metric("Avg Reward", f"{avg_reward:.2f}")
    
    with col3:
        total_trades = results_data.get('total_trades', 0)
        st.metric("Total Trades", f"{total_trades}")
    
    with col4:
        episodes = results_data.get('episodes', 0)
        st.metric("Episodes Trained", f"{episodes}")

# Detailed metrics table
st.subheader("📋 Detailed Metrics")

if strategy_type == 'Threshold Strategy':
    metrics = results_data.get('metrics', {})
    config = results_data.get('config', {})
    
    detailed_metrics = pd.DataFrame([
        ["Strategy Type", "LSTM + Threshold"],
        ["Total Return", f"{metrics.get('total_return', 0)*100:.2f}%"],
        ["Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.3f}"],
        ["Max Drawdown", f"{metrics.get('max_drawdown', 0)*100:.2f}%"],
        ["Hit Ratio", f"{metrics.get('hit_ratio', 0)*100:.1f}%"],
        ["Total Trades", metrics.get('total_trades', 0)],
        ["Profitable Trades", metrics.get('profitable_trades', 0)],
        ["Initial Value", f"${metrics.get('initial_value', 0):.2f}"],
        ["Final Value", f"${metrics.get('final_value', 0):.2f}"],
        ["Threshold K", config.get('k', 'N/A')],
        ["Fee Rate (bps)", config.get('fee_bps', 'N/A')]
    ], columns=["Metric", "Value"])

else:  # Custom DQN
    detailed_metrics = pd.DataFrame([
        ["Strategy Type", "Deep Q-Network"],
        ["Final Reward", f"{results_data.get('final_reward', 0):.3f}"],
        ["Average Reward", f"{results_data.get('avg_reward', 0):.3f}"],
        ["Total Trades", results_data.get('total_trades', 0)],
        ["Episodes Trained", results_data.get('episodes', 0)],
        ["Training Strategy", "Fast DQN"],
        ["Timestamp", results_data.get('timestamp', 'N/A')]
    ], columns=["Metric", "Value"])

st.dataframe(detailed_metrics, use_container_width=True, hide_index=True)

# Performance visualization for DQN
if strategy_type == 'Custom DQN' and 'all_rewards' in results_data:
    st.subheader("📈 DQN Training Progress")
    
    rewards = results_data['all_rewards']
    trades = results_data.get('all_trades', [])
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Rewards evolution
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=list(range(len(rewards))),
            y=rewards,
            mode='lines+markers',
            name='Episode Reward',
            line=dict(color='#1f77b4', width=2)
        ))
        
        # Moving average
        if len(rewards) > 5:
            ma_rewards = pd.Series(rewards).rolling(window=5).mean()
            fig.add_trace(go.Scatter(
                x=list(range(len(ma_rewards))),
                y=ma_rewards,
                mode='lines',
                name='5-Episode MA',
                line=dict(color='red', width=2, dash='dash')
            ))
        
        fig.update_layout(
            title="DQN Learning Progress - Rewards",
            xaxis_title="Episode",
            yaxis_title="Total Reward",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Trades evolution
        if trades:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(len(trades))),
                y=trades,
                mode='lines+markers',
                name='Trades per Episode',
                line=dict(color='orange', width=2)
            ))
            
            fig.update_layout(
                title="Trading Activity",
                xaxis_title="Episode",
                yaxis_title="Number of Trades",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

# Comparison section
st.subheader("🔍 Strategy Comparison")

if len(all_results) > 1:
    st.markdown("**Available Strategies for Comparison:**")
    
    comparison_data = []
    for result in all_results:
        try:
            if result['type'] == 'Threshold Strategy':
                with open(result['dir'] / "thresholds_results.json", 'r') as f:
                    data = json.load(f)
                metrics = data.get('metrics', {})
                comparison_data.append({
                    'Strategy': 'Threshold',
                    'Run': result['name'],
                    'Return (%)': metrics.get('total_return', 0) * 100,
                    'Sharpe': f"{metrics.get('sharpe_ratio', 0):.3f}",
                    'Max DD (%)': metrics.get('max_drawdown', 0) * 100,
                    'Trades': metrics.get('total_trades', 0),
                    'Hit Ratio (%)': metrics.get('hit_ratio', 0) * 100
                })
            else:  # DQN
                with open(result['dir'] / "results.json", 'r') as f:
                    data = json.load(f)
                comparison_data.append({
                    'Strategy': 'Custom DQN',
                    'Run': result['name'],
                    'Return (%)': 'N/A',
                    'Sharpe': 'N/A',
                    'Max DD (%)': 'N/A',
                    'Trades': data.get('total_trades', 0),
                    'Hit Ratio (%)': 'N/A'
                })
        except Exception as e:
            st.warning(f"Could not load data for {result['name']}: {e}")
    
    if comparison_data:
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        
        # Visual comparison
        st.subheader("📊 Visual Comparison")
        
        # Trades comparison
        trades_data = [(row['Strategy'] + '\n' + row['Run'][:15], row['Trades']) 
                      for row in comparison_data if isinstance(row['Trades'], (int, float))]
        
        if trades_data:
            labels, trades = zip(*trades_data)
            
            fig = go.Figure(data=[
                go.Bar(x=labels, y=trades, 
                      marker_color=['blue' if 'Threshold' in label else 'orange' for label in labels])
            ])
            
            fig.update_layout(
                title="Total Trades Comparison",
                xaxis_title="Strategy",
                yaxis_title="Number of Trades",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

# Quick launch section
st.subheader("🚀 Quick Launch")

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Run New Threshold Strategy:**")
    with st.form("threshold_form"):
        k_value = st.slider("Threshold K", 0.1, 2.0, 0.5, 0.1)
        fee_bps = st.number_input("Trading Fees (bps)", 0.0, 20.0, 4.0, 0.5)
        
        if st.form_submit_button("💡 Generate Command"):
            st.code(f"python -m src.run strategy --k {k_value} --fee_bps {fee_bps}")

with col2:
    st.markdown("**Train New DQN Agent:**")
    with st.form("dqn_form"):
        episodes = st.number_input("Training Episodes", 20, 200, 50, 10)
        
        if st.form_submit_button("🤖 Generate Commands"):
            st.code(f"python -c \"from src.dqn_fast import train_fast_dqn; train_fast_dqn('runtime/runs/infer_20251024_130208/signals.parquet', episodes={episodes})\"")

# Current Status
st.subheader("📋 Current System Status")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("**📊 LSTM Model:**")
    if Path("models/lstm/model.keras").exists():
        st.success("✅ Model Ready")
        st.text("Look-back: 180\nFeatures: 22\nTarget: ret5")
    else:
        st.error("❌ Model Missing")

with col2:
    st.markdown("**🧠 DQN Model:**")
    if Path("models/dqn/fast_policy.keras").exists():
        st.success("✅ Model Ready")
        st.text("Architecture: 64→32\nActions: 3\nState: 7D")
    else:
        st.error("❌ Model Missing")

with col3:
    st.markdown("**📁 Latest Signals:**")
    signals_dir = Path("runtime/runs/infer_20251024_130208")
    if signals_dir.exists():
        st.success("✅ Signals Available")
        st.text("Points: 9,820\nRange: 2025-07-12\nType: ret5_hat")
    else:
        st.error("❌ No Signals")

# Footer
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("*🎯 Crypto Trading MVP*")
with col2:
    st.markdown("*📈 LSTM + Custom DQN*")
with col3:
    st.markdown("*⚡ Built with Streamlit + TensorFlow*")