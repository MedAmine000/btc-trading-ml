"""
Custom DQN Implementation - Deep Q-Network for crypto trading.
Educational implementation with full control and transparency.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from collections import deque
import random
import logging
from pathlib import Path
import json
import matplotlib.pyplot as plt
from datetime import datetime

logger = logging.getLogger(__name__)

class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Store a transition in the buffer."""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample a batch of transitions."""
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
            
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=bool)
        )
    
    def __len__(self):
        return len(self.buffer)

class TradingEnvironment:
    """Advanced trading environment for DQN."""
    
    def __init__(self, df_signals, signal_col='ret5_hat', fee_rate=0.0004, initial_cash=10000):
        self.df = df_signals.copy()
        self.signal_col = signal_col
        self.fee_rate = fee_rate
        self.initial_cash = initial_cash
        
        # Action space: 0=HOLD, 1=BUY, 2=SELL
        self.n_actions = 3
        
        # State space: [signal, intensity, position, unrealized_pnl, volatility, momentum, rsi]
        self.state_size = 7
        
        # Precompute technical indicators
        self._compute_technical_indicators()
        self.reset()
    
    def _compute_technical_indicators(self):
        """Precompute technical indicators for faster state calculation."""
        # Volatility (20-period rolling std of returns)
        returns = self.df['close'].pct_change()
        self.df['volatility'] = returns.rolling(20).std().fillna(0)
        
        # Momentum (5-period price change)
        self.df['momentum'] = self.df['close'].pct_change(5).fillna(0)
        
        # Simple RSI approximation
        delta = self.df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        self.df['rsi'] = (100 - (100 / (1 + rs))).fillna(50) / 100  # Normalized to [0,1]
    
    def reset(self):
        """Reset environment to initial state."""
        self.current_step = 30  # Start after indicators are computed
        self.position = 0  # 0=flat, 1=long
        self.entry_price = 0.0
        self.cash = self.initial_cash
        self.total_fees = 0.0
        self.trade_count = 0
        self.equity_history = [self.initial_cash]
        
        return self._get_state()
    
    def _get_state(self):
        """Get current state observation."""
        if self.current_step >= len(self.df):
            return np.zeros(self.state_size, dtype=np.float32)
        
        row = self.df.iloc[self.current_step]
        
        # Signal and intensity
        signal = row[self.signal_col]
        intensity = min(abs(signal), 5.0)  # Cap intensity
        
        # Current position
        position = float(self.position)
        
        # Unrealized PnL if in position
        if self.position == 1:
            current_price = row['close']
            unrealized_pnl = (current_price - self.entry_price) / self.entry_price
            unrealized_pnl = np.clip(unrealized_pnl, -1.0, 1.0)  # Cap at ±100%
        else:
            unrealized_pnl = 0.0
        
        # Technical indicators
        volatility = min(row['volatility'], 0.1)  # Cap volatility
        momentum = np.clip(row['momentum'], -0.2, 0.2)  # Cap momentum
        rsi = row['rsi']
        
        return np.array([signal, intensity, position, unrealized_pnl, 
                        volatility, momentum, rsi], dtype=np.float32)
    
    def step(self, action):
        """Execute action and return next state, reward, done."""
        if self.current_step >= len(self.df) - 1:
            return self._get_state(), 0.0, True
        
        current_price = self.df.iloc[self.current_step]['close']
        reward = 0.0
        
        # Execute action
        if action == 1 and self.position == 0:  # BUY (go long)
            self.position = 1
            self.entry_price = current_price
            fee = current_price * self.fee_rate
            self.total_fees += fee
            self.trade_count += 1
            reward = -0.001  # Small penalty for trading
            
        elif action == 2 and self.position == 1:  # SELL (close long)
            pnl = current_price - self.entry_price
            fee = current_price * self.fee_rate
            self.total_fees += fee
            self.trade_count += 1
            
            # Normalized reward
            pnl_pct = (pnl - fee) / self.entry_price
            reward = pnl_pct * 10  # Scale reward
            
            self.position = 0
            self.entry_price = 0.0
        
        # Update equity
        if self.position == 1:
            unrealized_pnl = current_price - self.entry_price
            current_equity = self.cash + unrealized_pnl - self.total_fees
        else:
            current_equity = self.cash - self.total_fees
        
        self.equity_history.append(current_equity)
        
        # Move to next step
        self.current_step += 1
        next_state = self._get_state()
        
        done = self.current_step >= len(self.df) - 1
        
        return next_state, reward, done
    
    def get_portfolio_value(self):
        """Get current portfolio value."""
        if self.current_step >= len(self.df):
            return self.cash
        
        current_price = self.df.iloc[self.current_step]['close']
        
        if self.position == 1:
            unrealized_pnl = current_price - self.entry_price
            return self.cash + unrealized_pnl - self.total_fees
        else:
            return self.cash - self.total_fees

class DQNAgent:
    """Deep Q-Network Agent for trading."""
    
    def __init__(self, state_size, action_size, learning_rate=0.001):
        self.state_size = state_size
        self.action_size = action_size
        self.learning_rate = learning_rate
        
        # Hyperparameters
        self.epsilon = 1.0  # Exploration rate
        self.epsilon_min = 0.01
        self.epsilon_decay = 0.995
        self.gamma = 0.95  # Discount factor
        self.batch_size = 32
        
        # Neural networks
        self.q_network = self._build_model()
        self.target_network = self._build_model()
        self.update_target_network()
        
        # Experience replay
        self.memory = ReplayBuffer(50000)
        
        # Training history
        self.losses = []
        self.rewards_history = []
    
    def _build_model(self):
        """Build the neural network for Q-value approximation."""
        model = keras.Sequential([
            layers.Dense(128, activation='relu', input_shape=(self.state_size,)),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.1),
            
            layers.Dense(self.action_size, activation='linear')
        ])
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )
        
        return model
    
    def update_target_network(self):
        """Copy weights from main network to target network."""
        self.target_network.set_weights(self.q_network.get_weights())
    
    def remember(self, state, action, reward, next_state, done):
        """Store experience in replay buffer."""
        self.memory.push(state, action, reward, next_state, done)
    
    def act(self, state, training=True):
        """Choose action using epsilon-greedy policy."""
        if training and np.random.random() <= self.epsilon:
            return np.random.choice(self.action_size)
        
        q_values = self.q_network.predict(state.reshape(1, -1), verbose=0)
        return np.argmax(q_values[0])
    
    def replay(self):
        """Train the agent on a batch of experiences."""
        if len(self.memory) < self.batch_size:
            return
        
        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        
        # Predict Q-values for current states
        current_q_values = self.q_network.predict(states, verbose=0)
        
        # Predict Q-values for next states using target network
        next_q_values = self.target_network.predict(next_states, verbose=0)
        
        # Compute target Q-values
        target_q_values = current_q_values.copy()
        
        for i in range(self.batch_size):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # Train the network
        history = self.q_network.fit(states, target_q_values, epochs=1, verbose=0)
        self.losses.append(history.history['loss'][0])
        
        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, filepath):
        """Save the trained model."""
        self.q_network.save(filepath)
        
        # Save additional info
        info = {
            'epsilon': float(self.epsilon),
            'losses': self.losses[-1000:],  # Last 1000 losses
            'state_size': self.state_size,
            'action_size': self.action_size
        }
        
        info_path = Path(filepath).parent / 'dqn_info.json'
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
    
    def load(self, filepath):
        """Load a trained model."""
        self.q_network = keras.models.load_model(filepath)
        self.target_network = keras.models.load_model(filepath)
        
        # Load additional info if available
        info_path = Path(filepath).parent / 'dqn_info.json'
        if info_path.exists():
            with open(info_path, 'r') as f:
                info = json.load(f)
            self.epsilon = info.get('epsilon', 0.01)
            self.losses = info.get('losses', [])

def train_dqn(signals_path: str, episodes=500, save_every=100):
    """Train the DQN agent."""
    logger.info(f"=== Training DQN for {episodes} episodes ===")
    
    # Load data
    df_signals = pd.read_parquet(signals_path)
    logger.info(f"Loaded {len(df_signals)} data points")
    
    # Create environment and agent
    env = TradingEnvironment(df_signals)
    agent = DQNAgent(env.state_size, env.n_actions)
    
    # Training metrics
    episode_rewards = []
    episode_trades = []
    
    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        steps = 0
        
        while True:
            action = agent.act(state, training=True)
            next_state, reward, done = env.step(action)
            
            agent.remember(state, action, reward, next_state, done)
            total_reward += reward
            state = next_state
            steps += 1
            
            if done:
                break
        
        # Train agent
        if len(agent.memory) > agent.batch_size:
            agent.replay()
        
        # Update target network
        if episode % 10 == 0:
            agent.update_target_network()
        
        # Log progress
        episode_rewards.append(total_reward)
        episode_trades.append(env.trade_count)
        
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            avg_trades = np.mean(episode_trades[-50:])
            logger.info(f"Episode {episode:4d} | Avg Reward: {avg_reward:8.3f} | "
                       f"Avg Trades: {avg_trades:5.1f} | Epsilon: {agent.epsilon:.3f}")
        
        # Save model periodically
        if episode % save_every == 0 and episode > 0:
            model_dir = Path("models/dqn")
            model_dir.mkdir(parents=True, exist_ok=True)
            agent.save(model_dir / "policy.keras")
            logger.info(f"Model saved at episode {episode}")
    
    # Final save
    model_dir = Path("models/dqn")
    model_dir.mkdir(parents=True, exist_ok=True)
    agent.save(model_dir / "policy.keras")
    
    # Save training history
    results = {
        'episode_rewards': episode_rewards,
        'episode_trades': episode_trades,
        'final_epsilon': float(agent.epsilon),
        'total_episodes': episodes
    }
    
    with open(model_dir / "training_history.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("DQN training completed!")
    return str(model_dir / "policy.keras")

def evaluate_dqn(signals_path: str, model_path: str = "models/dqn/policy.keras"):
    """Evaluate the trained DQN agent."""
    logger.info("=== Evaluating DQN Agent ===")
    
    # Load data and model
    df_signals = pd.read_parquet(signals_path)
    env = TradingEnvironment(df_signals)
    
    agent = DQNAgent(env.state_size, env.n_actions)
    agent.load(model_path)
    agent.epsilon = 0.0  # No exploration during evaluation
    
    # Run evaluation
    state = env.reset()
    actions_taken = []
    portfolio_values = []
    
    while True:
        action = agent.act(state, training=False)
        next_state, reward, done = env.step(action)
        
        actions_taken.append(['HOLD', 'BUY', 'SELL'][action])
        portfolio_values.append(env.get_portfolio_value())
        
        state = next_state
        
        if done:
            break
    
    # Calculate performance metrics
    initial_value = env.initial_cash
    final_value = portfolio_values[-1]
    total_return = (final_value - initial_value) / initial_value
    
    # Create results
    results = {
        'strategy': 'dqn_custom',
        'model_path': model_path,
        'metrics': {
            'total_return': total_return,
            'initial_value': initial_value,
            'final_value': final_value,
            'total_trades': env.trade_count,
            'total_fees': env.total_fees,
            'total_steps': len(portfolio_values)
        },
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S')
    }
    
    # Save detailed results
    run_id = f"dqn_{results['timestamp']}"
    output_dir = Path("runtime/runs") / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save portfolio evolution
    portfolio_df = pd.DataFrame({
        'step': range(len(portfolio_values)),
        'portfolio_value': portfolio_values,
        'action': actions_taken,
        'timestamp': df_signals.index[env.current_step-len(portfolio_values):env.current_step]
    })
    portfolio_df.to_parquet(output_dir / "portfolio_evolution.parquet")
    
    # Save metrics
    with open(output_dir / "metrics.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Portfolio value
    plt.subplot(2, 1, 1)
    plt.plot(portfolio_values)
    plt.title(f'DQN Portfolio Evolution (Return: {total_return:.2%})')
    plt.ylabel('Portfolio Value ($)')
    plt.grid(True, alpha=0.3)
    
    # Action distribution
    plt.subplot(2, 1, 2)
    action_counts = pd.Series(actions_taken).value_counts()
    action_counts.plot(kind='bar')
    plt.title('Action Distribution')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "dqn_performance.png", dpi=150, bbox_inches='tight')
    plt.close()
    
    logger.info(f"DQN evaluation completed:")
    logger.info(f"  Total Return: {total_return:.2%}")
    logger.info(f"  Final Value: ${final_value:,.2f}")
    logger.info(f"  Total Trades: {env.trade_count}")
    logger.info(f"  Results saved to: {output_dir}")
    
    return results

def main():
    """Main function for DQN operations."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Custom DQN for Crypto Trading")
    parser.add_argument('command', choices=['train', 'eval'], help='Command to execute')
    parser.add_argument('--signals', required=True, help='Path to signals parquet file')
    parser.add_argument('--episodes', type=int, default=500, help='Training episodes')
    parser.add_argument('--model', default='models/dqn/policy.keras', help='Model path')
    
    args = parser.parse_args()
    
    if args.command == 'train':
        train_dqn(args.signals, args.episodes)
    elif args.command == 'eval':
        evaluate_dqn(args.signals, args.model)

if __name__ == "__main__":
    main()