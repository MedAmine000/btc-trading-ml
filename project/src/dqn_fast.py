""""""

Deep Q-Network implementation for Bitcoin trading.DQN Ultra-Rapide Enhanced - Version enrichie avec données complètes pour dashboard.

Fast training version optimized for rapid experimentation."""

"""

import numpy as np

import numpy as npimport pandas as pd

import pandas as pdimport tensorflow as tf

import tensorflow as tffrom tensorflow import keras

from tensorflow import kerasfrom tensorflow.keras import layers

from tensorflow.keras import layersfrom collections import deque

from collections import dequeimport random

import randomimport logging

import loggingfrom pathlib import Path

from pathlib import Pathimport json

import jsonfrom datetime import datetime

from datetime import datetime

logger = logging.getLogger(__name__)

logger = logging.getLogger(__name__)

class FastTradingEnvironment:

    """Environnement de trading RAPIDE avec logging détaillé."""

class FastTradingEnvironment:    

    """Trading environment optimized for fast training."""    def __init__(self, df_signals, max_steps=500, signal_col='ret5_hat'):

            self.df_full = df_signals.copy()

    def __init__(self, df_signals, max_steps=500, signal_col='ret5_hat'):        self.signal_col = signal_col

        self.df_full = df_signals.copy()        self.max_steps = max_steps

        self.signal_col = signal_col        

        self.max_steps = max_steps        # Échantillonnage intelligent

                step_size = max(1, len(df_signals) // max_steps)

        # Sample data for faster training        self.df = df_signals.iloc[::step_size].copy()

        step_size = max(1, len(df_signals) // max_steps)        

        self.df = df_signals.iloc[::step_size].copy()        logger.info(f"⚡ Fast mode: {len(self.df_full)} → {len(self.df)} steps")

                

        logger.info(f"Fast mode: {len(self.df_full)} -> {len(self.df)} steps")        self.n_actions = 3

                self.state_size = 7

        self.n_actions = 3  # Hold, Buy, Sell        self.fee_rate = 0.0004

        self.state_size = 7        self.initial_cash = 10000

        self.fee_rate = 0.0004        

        self.initial_cash = 10000        # Logging détaillé

                self.episode_log = []

        self._compute_indicators()        self.all_actions = []

        self.reset()        self.all_states = []

            self.all_rewards = []

    def _compute_indicators(self):        self.all_positions = []

        """Compute technical indicators for state representation."""        self.trade_history = []

        returns = self.df['close'].pct_change().fillna(0)        

        self.df['volatility'] = returns.rolling(5, min_periods=1).std().fillna(0)        self._compute_indicators_fast()

        self.df['momentum'] = self.df['close'].pct_change(3).fillna(0)        self.reset()

            

        # Simple RSI calculation    def _compute_indicators_fast(self):

        delta = self.df['close'].diff()        """Calcul rapide des indicateurs."""

        gain = delta.where(delta > 0, 0).rolling(7, min_periods=1).mean()        returns = self.df['close'].pct_change().fillna(0)

        loss = (-delta.where(delta < 0, 0)).rolling(7, min_periods=1).mean()        self.df['volatility'] = returns.rolling(5, min_periods=1).std().fillna(0)

        rs = gain / (loss + 1e-8)        self.df['momentum'] = self.df['close'].pct_change(3).fillna(0)

        self.df['rsi'] = (100 - (100 / (1 + rs))).fillna(50) / 100        

            # RSI simple

    def reset(self):        delta = self.df['close'].diff()

        """Reset environment to initial state."""        gain = delta.where(delta > 0, 0).rolling(7, min_periods=1).mean()

        self.current_step = 0        loss = (-delta.where(delta < 0, 0)).rolling(7, min_periods=1).mean()

        self.position = 0  # 0=flat, 1=long        rs = gain / (loss + 1e-8)

        self.entry_price = 0.0        self.df['rsi'] = (100 - (100 / (1 + rs))).fillna(50) / 100

        self.cash = self.initial_cash    

        self.total_fees = 0.0    def reset(self):

        self.trade_count = 0        """Reset avec logging."""

                self.current_step = 0

        return self._get_state()        self.position = 0

            self.entry_price = 0.0

    def _get_state(self):        self.cash = self.initial_cash

        """Get current state representation."""        self.total_fees = 0.0

        if self.current_step >= len(self.df):        self.trade_count = 0

            return np.zeros(self.state_size, dtype=np.float32)        

                # Reset logs pour nouvel épisode

        row = self.df.iloc[self.current_step]        self.episode_log = []

                

        signal = row[self.signal_col]        return self._get_state()

        intensity = min(abs(signal), 1.0)    

        position = float(self.position)    def _get_state(self):

                """État avec logging."""

        if self.position == 1:        if self.current_step >= len(self.df):

            unrealized_pnl = np.clip((row['close'] - self.entry_price) / self.entry_price, -0.5, 0.5)            state = np.zeros(self.state_size, dtype=np.float32)

        else:        else:

            unrealized_pnl = 0.0            row = self.df.iloc[self.current_step]

                    

        volatility = min(row['volatility'], 0.05)            signal = row[self.signal_col]

        momentum = np.clip(row['momentum'], -0.1, 0.1)            intensity = min(abs(signal), 1.0)

        rsi = row['rsi']            position = float(self.position)

                    

        return np.array([signal, intensity, position, unrealized_pnl,             if self.position == 1:

                        volatility, momentum, rsi], dtype=np.float32)                unrealized_pnl = np.clip((row['close'] - self.entry_price) / self.entry_price, -0.5, 0.5)

                else:

    def step(self, action):                unrealized_pnl = 0.0

        """Execute one step in the environment."""            

        if self.current_step >= len(self.df) - 1:            volatility = min(row['volatility'], 0.05)

            return self._get_state(), 0.0, True            momentum = np.clip(row['momentum'], -0.1, 0.1)

                    rsi = row['rsi']

        current_price = self.df.iloc[self.current_step]['close']            

        reward = 0.0            state = np.array([signal, intensity, position, unrealized_pnl, 

                                    volatility, momentum, rsi], dtype=np.float32)

        # Execute action        

        if action == 1 and self.position == 0:  # Buy        # Log state

            self.position = 1        self.all_states.append(state.copy())

            self.entry_price = current_price        

            self.trade_count += 1        return state

            reward = -0.001  # Small penalty for transaction cost    

                def step(self, action):

        elif action == 2 and self.position == 1:  # Sell        """Step avec logging détaillé."""

            pnl_pct = (current_price - self.entry_price) / self.entry_price        if self.current_step >= len(self.df) - 1:

            reward = pnl_pct * 10  # Scale reward            return self._get_state(), 0.0, True

                    

            self.position = 0        current_price = self.df.iloc[self.current_step]['close']

            self.entry_price = 0.0        reward = 0.0

            self.trade_count += 1        action_taken = False

                

        self.current_step += 1        # Actions avec logging

        return self._get_state(), reward, self.current_step >= len(self.df) - 1        if action == 1 and self.position == 0:  # BUY

            self.position = 1

    @property            self.entry_price = current_price

    def portfolio_value(self):            self.trade_count += 1

        """Calculate current portfolio value."""            reward = -0.001

        if self.position == 1 and self.current_step < len(self.df):            action_taken = True

            current_price = self.df.iloc[self.current_step]['close']            

            return self.cash + (current_price - self.entry_price) / self.entry_price * self.cash            # Log trade

        return self.cash            self.trade_history.append({

                'step': self.current_step,

                'action': 'BUY',

class FastDQNAgent:                'price': current_price,

    """DQN agent optimized for fast training."""                'timestamp': self.df.index[self.current_step] if hasattr(self.df.index, '__getitem__') else self.current_step

                })

    def __init__(self, state_size, action_size):            

        self.state_size = state_size        elif action == 2 and self.position == 1:  # SELL

        self.action_size = action_size            pnl_pct = (current_price - self.entry_price) / self.entry_price

                    reward = pnl_pct * 10

        # Hyperparameters            action_taken = True

        self.epsilon = 0.8            

        self.epsilon_min = 0.05            # Log trade

        self.epsilon_decay = 0.98            self.trade_history.append({

        self.gamma = 0.9                'step': self.current_step,

        self.batch_size = 32                'action': 'SELL',

                        'price': current_price,

        # Neural networks                'pnl_pct': pnl_pct,

        self.q_network = self._build_model()                'timestamp': self.df.index[self.current_step] if hasattr(self.df.index, '__getitem__') else self.current_step

        self.target_network = self._build_model()            })

        self.update_target_network()            

                    self.position = 0

        # Experience replay            self.entry_price = 0.0

        self.memory = deque(maxlen=10000)            self.trade_count += 1

            

    def _build_model(self):        # Log step

        """Build neural network for Q-value approximation."""        step_log = {

        model = keras.Sequential([            'step': self.current_step,

            layers.Dense(64, activation='relu', input_shape=(self.state_size,)),            'action': action,

            layers.Dense(32, activation='relu'),            'action_name': ['HOLD', 'BUY', 'SELL'][action],

            layers.Dense(self.action_size, activation='linear')            'action_taken': action_taken,

        ])            'reward': reward,

                    'position': self.position,

        model.compile(            'price': current_price,

            optimizer=keras.optimizers.Adam(learning_rate=0.003),            'total_trades': self.trade_count

            loss='mse'        }

        )        self.episode_log.append(step_log)

        return model        

            # Log global

    def update_target_network(self):        self.all_actions.append(action)

        """Update target network with current network weights."""        self.all_rewards.append(reward)

        self.target_network.set_weights(self.q_network.get_weights())        self.all_positions.append(self.position)

            

    def remember(self, state, action, reward, next_state, done):        self.current_step += 1

        """Store experience in replay buffer."""        return self._get_state(), reward, self.current_step >= len(self.df) - 1

        self.memory.append((state, action, reward, next_state, done))

    class FastDQNAgent:

    def act(self, state):    """Agent DQN avec logging."""

        """Choose action using epsilon-greedy policy."""    

        if np.random.random() <= self.epsilon:    def __init__(self, state_size, action_size):

            return np.random.choice(self.action_size)        self.state_size = state_size

                self.action_size = action_size

        q_values = self.q_network.predict(state.reshape(1, -1), verbose=0)        

        return np.argmax(q_values[0])        self.epsilon = 0.8

            self.epsilon_min = 0.05

    def replay(self):        self.epsilon_decay = 0.98

        """Train the model on a batch of experiences."""        self.gamma = 0.9

        if len(self.memory) < self.batch_size:        self.batch_size = 32

            return 0.0        

                self.q_network = self._build_fast_model()

        batch = random.sample(self.memory, self.batch_size)        self.target_network = self._build_fast_model()

        states, actions, rewards, next_states, dones = zip(*batch)        self.update_target_network()

                

        states = np.array(states, dtype=np.float32)        self.memory = deque(maxlen=10000)

        next_states = np.array(next_states, dtype=np.float32)        

                # Logs

        current_q = self.q_network.predict(states, verbose=0)        self.training_log = []

        next_q = self.target_network.predict(next_states, verbose=0)    

            def _build_fast_model(self):

        for i in range(self.batch_size):        """Modèle léger."""

            if dones[i]:        model = keras.Sequential([

                current_q[i][actions[i]] = rewards[i]            layers.Dense(64, activation='relu', input_shape=(self.state_size,)),

            else:            layers.Dense(32, activation='relu'),

                current_q[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q[i])            layers.Dense(self.action_size, activation='linear')

                ])

        history = self.q_network.fit(states, current_q, epochs=1, verbose=0)        

        loss = history.history['loss'][0]        model.compile(

                    optimizer=keras.optimizers.Adam(learning_rate=0.003),

        if self.epsilon > self.epsilon_min:            loss='mse'

            self.epsilon *= self.epsilon_decay        )

                return model

        return loss    

    def update_target_network(self):

        self.target_network.set_weights(self.q_network.get_weights())

def train_fast_dqn_enhanced(signals_path: str, episodes=50):    

    """Train DQN with comprehensive logging."""    def remember(self, state, action, reward, next_state, done):

    print(f"Starting Enhanced Fast DQN Training - {episodes} episodes")        self.memory.append((state, action, reward, next_state, done))

        

    df_signals = pd.read_parquet(signals_path)    def act(self, state):

    print(f"Loaded {len(df_signals)} signals")        if np.random.random() <= self.epsilon:

                return np.random.choice(self.action_size)

    env = FastTradingEnvironment(df_signals, max_steps=500)        

    print(f"Fast mode: {len(df_signals)} -> {len(env.df)} steps")        q_values = self.q_network.predict(state.reshape(1, -1), verbose=0)

            return np.argmax(q_values[0])

    agent = FastDQNAgent(env.state_size, env.n_actions)    

    print("Agent ready")    def replay(self):

            if len(self.memory) < self.batch_size:

    episode_rewards = []            return 0.0

    episode_trades = []        

    episode_losses = []        batch = random.sample(self.memory, self.batch_size)

            states, actions, rewards, next_states, dones = zip(*batch)

    print("\nStarting training episodes...")        

            states = np.array(states, dtype=np.float32)

    for episode in range(episodes):        next_states = np.array(next_states, dtype=np.float32)

        state = env.reset()        

        total_reward = 0        current_q = self.q_network.predict(states, verbose=0)

        episode_loss = 0        next_q = self.target_network.predict(next_states, verbose=0)

                

        for step in range(env.max_steps):        total_loss = 0.0

            action = agent.act(state)        for i in range(self.batch_size):

            next_state, reward, done = env.step(action)            if dones[i]:

            agent.remember(state, action, reward, next_state, done)                current_q[i][actions[i]] = rewards[i]

                        else:

            total_reward += reward                current_q[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q[i])

            state = next_state        

                    history = self.q_network.fit(states, current_q, epochs=1, verbose=0)

            if done:        loss = history.history['loss'][0]

                break        

                if self.epsilon > self.epsilon_min:

        # Training            self.epsilon *= self.epsilon_decay

        if len(agent.memory) > agent.batch_size:        

            loss = agent.replay()        return loss

            episode_loss = loss

        def train_fast_dqn_enhanced(signals_path: str, episodes=50):

        if episode % 5 == 0:    """Training DQN avec données complètes."""

            agent.update_target_network()    print(f"🚀 STARTING ENHANCED FAST DQN Training - {episodes} episodes")

            

        episode_rewards.append(total_reward)    df_signals = pd.read_parquet(signals_path)

        episode_trades.append(env.trade_count)    print(f"✅ Loaded {len(df_signals)} signals")

        episode_losses.append(episode_loss)    

            env = FastTradingEnvironment(df_signals, max_steps=500)

        print(f"Episode {episode:3d}/{episodes-1} | Reward: {total_reward:6.2f} | "    print(f"⚡ Fast mode: {len(df_signals)} → {len(env.df)} steps")

              f"Trades: {env.trade_count:3d} | ε: {agent.epsilon:.3f} | Loss: {episode_loss:.4f}")    

            agent = FastDQNAgent(env.state_size, env.n_actions)

        if episode % 10 == 0 and episode > 0:    print("✅ Agent ready")

            avg_reward = np.mean(episode_rewards[-10:])    

            avg_trades = np.mean(episode_trades[-10:])    episode_rewards = []

            print(f"Last 10 episodes avg: Reward={avg_reward:6.2f}, Trades={avg_trades:4.1f}")    episode_trades = []

        episode_losses = []

    print("\nSaving enhanced model and results...")    

        print("\n🎮 Starting training episodes...")

    # Save model    

    model_dir = Path("models/dqn")    for episode in range(episodes):

    model_dir.mkdir(parents=True, exist_ok=True)        state = env.reset()

    agent.q_network.save(model_dir / "fast_policy_enhanced.keras")        total_reward = 0

            episode_loss = 0

    # Prepare results        steps_taken = 0

    def make_json_safe(obj):        

        """Convert objects to JSON-serializable types."""        for step in range(env.max_steps):

        if isinstance(obj, dict):            action = agent.act(state)

            return {k: make_json_safe(v) for k, v in obj.items()}            next_state, reward, done = env.step(action)

        elif isinstance(obj, list):            agent.remember(state, action, reward, next_state, done)

            return [make_json_safe(item) for item in obj]            

        elif hasattr(obj, 'timestamp'):            total_reward += reward

            return str(obj)            state = next_state

        elif hasattr(obj, 'to_pydatetime'):            steps_taken += 1

            return obj.strftime('%Y-%m-%d %H:%M:%S')            

        elif isinstance(obj, (np.integer, np.floating)):            if done:

            return float(obj)                break

        elif isinstance(obj, np.ndarray):        

            return obj.tolist()        # Training

        else:        if len(agent.memory) > agent.batch_size:

            return obj            loss = agent.replay()

                episode_loss = loss

    # Results summary        

    results = {        if episode % 5 == 0:

        'strategy': 'dqn_fast_enhanced',            agent.update_target_network()

        'episodes': episodes,        

        'final_reward': episode_rewards[-1],        episode_rewards.append(total_reward)

        'avg_reward': np.mean(episode_rewards[-10:]),        episode_trades.append(env.trade_count)

        'total_trades': episode_trades[-1],        episode_losses.append(episode_loss)

        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),        

        'episode_rewards': episode_rewards,        print(f"Episode {episode:3d}/{episodes-1} | Reward: {total_reward:6.2f} | "

        'episode_trades': episode_trades,              f"Trades: {env.trade_count:3d} | ε: {agent.epsilon:.3f} | Loss: {episode_loss:.4f}")

        'episode_losses': episode_losses,        

        'final_epsilon': agent.epsilon,        if episode % 10 == 0 and episode > 0:

        'model_path': 'models/dqn/fast_policy_enhanced.keras',            avg_reward = np.mean(episode_rewards[-10:])

        'data_points': len(env.df),            avg_trades = np.mean(episode_trades[-10:])

        'max_steps_per_episode': env.max_steps            print(f"📈 Last 10 episodes avg: Reward={avg_reward:6.2f}, Trades={avg_trades:4.1f}")

    }    

        print("\n💾 Saving enhanced model and results...")

    # Clean results for JSON serialization    

    results_clean = make_json_safe(results)    # Sauvegarde modèle

        model_dir = Path("models/dqn")

    # Save results    model_dir.mkdir(parents=True, exist_ok=True)

    output_dir = Path("runtime/runs") / f"dqn_enhanced_{results['timestamp']}"    agent.q_network.save(model_dir / "fast_policy_enhanced.keras")

    output_dir.mkdir(parents=True, exist_ok=True)    

    # Analyse des actions

    with open(output_dir / "results.json", 'w') as f:    action_counts = {

        json.dump(results_clean, f, indent=2)        'HOLD': env.all_actions.count(0),

            'BUY': env.all_actions.count(1),

    print("Enhanced Fast DQN Training Complete")        'SELL': env.all_actions.count(2)

    print(f"Final Stats:")    }

    print(f"   Final reward: {episode_rewards[-1]:.2f}")    

    print(f"   Average reward (last 10): {np.mean(episode_rewards[-10:]):.2f}")    # Résultats enrichis

    print(f"   Total trades: {episode_trades[-1]}")    results = {

    print(f"   Results saved: {output_dir}")        'strategy': 'dqn_fast_enhanced',

            'episodes': episodes,

    return results, output_dir        'final_reward': episode_rewards[-1],

        'avg_reward': np.mean(episode_rewards[-10:]),

        'total_trades': episode_trades[-1],

if __name__ == "__main__":        

    results, output_dir = train_fast_dqn_enhanced(        # Historique détaillé

        'runtime/runs/infer_20251024_130208/signals.parquet',         'episode_rewards': episode_rewards,

        episodes=30        'episode_trades': episode_trades,

    )        'episode_losses': episode_losses,

    print(f"Enhanced DQN completed: {results['final_reward']:.2f}")        
        # Actions détaillées
        'action_distribution': action_counts,
        'action_percentages': {k: (v/len(env.all_actions))*100 for k, v in action_counts.items()},
        'total_actions': len(env.all_actions),
        
        # Trades détaillés
        'trade_history': env.trade_history,
        'profitable_trades': len([t for t in env.trade_history if t.get('pnl_pct', 0) > 0]),
        
        # States et rewards
        'reward_stats': {
            'mean': float(np.mean(env.all_rewards)),
            'std': float(np.std(env.all_rewards)),
            'min': float(np.min(env.all_rewards)),
            'max': float(np.max(env.all_rewards)),
            'positive_rewards': int(np.sum(np.array(env.all_rewards) > 0)),
            'negative_rewards': int(np.sum(np.array(env.all_rewards) < 0))
        },
        
        # Métadonnées
        'timestamp': datetime.now().strftime('%Y%m%d_%H%M%S'),
        'model_path': 'models/dqn/fast_policy_enhanced.keras',
        'data_points': len(env.df),
        'max_steps_per_episode': env.max_steps
    }
    
    # Fonction pour rendre les données JSON-safe
    def make_json_safe(obj):
        """Convertit les objets non-JSON en types compatibles."""
        if isinstance(obj, dict):
            return {k: make_json_safe(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_json_safe(item) for item in obj]
        elif hasattr(obj, 'timestamp'):  # pandas Timestamp
            return str(obj)
        elif hasattr(obj, 'to_pydatetime'):  # pandas Timestamp
            return obj.strftime('%Y-%m-%d %H:%M:%S')
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj
    
    # Nettoyer les résultats
    results_clean = make_json_safe(results)
    
    # Sauvegarde résultats
    output_dir = Path("runtime/runs") / f"dqn_enhanced_{results['timestamp']}"
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "results.json", 'w') as f:
        json.dump(results_clean, f, indent=2)    # Sauvegarde données détaillées pour dashboard
    detailed_data = {
        'episode_log': env.episode_log[-500:],  # Dernier épisode
        'all_actions_sample': env.all_actions[-1000:],  # Sample
        'all_rewards_sample': env.all_rewards[-1000:],
        'all_positions_sample': env.all_positions[-1000:],
        'price_data': env.df[['close', 'ret5_hat', 'volatility', 'momentum', 'rsi']].to_dict('records')
    }
    
    # Nettoyer les données détaillées
    detailed_data_clean = make_json_safe(detailed_data)

    with open(output_dir / "detailed_data.json", 'w') as f:
        json.dump(detailed_data_clean, f, indent=2)
    
    print("✅ ENHANCED FAST DQN TRAINING COMPLETE")
    print(f"📊 Final Stats:")
    print(f"   🎯 Final reward: {episode_rewards[-1]:.2f}")
    print(f"   📈 Average reward (last 10): {np.mean(episode_rewards[-10:]):.2f}")
    print(f"   💰 Total trades: {episode_trades[-1]}")
    print(f"   🎮 Action distribution: {action_counts}")
    print(f"   📁 Results saved: {output_dir}")
    
    return results, output_dir

if __name__ == "__main__":
    results, output_dir = train_fast_dqn_enhanced(
        'runtime/runs/infer_20251024_130208/signals.parquet', 
        episodes=30
    )
    print(f"✅ Enhanced DQN completed: {results['final_reward']:.2f}")