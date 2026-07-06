"""
Deep Q-Network (DQN) Agent for Crop Insurance Decision Making
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from collections import deque
from typing import Tuple, List, Optional

from rl.replay_buffer import ReplayBuffer


class DQNNetwork(nn.Module):
    """
    Deep Q-Network for estimating Q-values
    
    Takes state as input and outputs Q-values for each action
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(DQNNetwork, self).__init__()
        
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc4 = nn.Linear(hidden_dim // 2, action_dim)
        
        # Batch normalization
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.bn3 = nn.BatchNorm1d(hidden_dim // 2)
        
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network"""
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.fc2(x)))
        x = F.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.fc4(x)
        return x


class DuelingDQNNetwork(nn.Module):
    """
    Dueling DQN Network with separate value and advantage streams
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 256):
        super(DuelingDQNNetwork, self).__init__()
        
        # Shared feature layer
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, action_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network"""
        features = self.feature_layer(x)
        
        value = self.value_stream(features)
        advantage = self.advantage_stream(features)
        
        # Combine value and advantage
        q_values = value + advantage - advantage.mean(dim=1, keepdim=True)
        
        return q_values


class DQNAgent:
    """
    DQN Agent for Crop Insurance Decision Making
    
    Implements:
    - Epsilon-greedy exploration
    - Experience replay
    - Target network updates
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 2,
        hidden_dim: int = 256,
        learning_rate: float = 0.0005,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        replay_buffer_size: int = 100000,
        batch_size: int = 64,
        target_update_freq: int = 10,
        device: str = 'cuda',
        use_dueling: bool = True
    ):
        """
        Initialize DQN Agent
        
        Args:
            state_dim: Dimension of state space
            action_dim: Dimension of action space
            hidden_dim: Hidden layer dimension
            learning_rate: Learning rate for optimizer
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Decay rate for exploration
            replay_buffer_size: Capacity of replay buffer
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates
            device: Device to use ('cuda' or 'cpu')
            use_dueling: Whether to use dueling DQN architecture
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.use_dueling = use_dueling
        
        # Networks
        if use_dueling:
            self.online_network = DuelingDQNNetwork(
                state_dim, action_dim, hidden_dim
            ).to(self.device)
            self.target_network = DuelingDQNNetwork(
                state_dim, action_dim, hidden_dim
            ).to(self.device)
        else:
            self.online_network = DQNNetwork(
                state_dim, action_dim, hidden_dim
            ).to(self.device)
            self.target_network = DQNNetwork(
                state_dim, action_dim, hidden_dim
            ).to(self.device)
        
        # Copy weights to target network
        self.target_network.load_state_dict(self.online_network.state_dict())
        
        # Optimizer
        self.optimizer = torch.optim.Adam(
            self.online_network.parameters(), 
            lr=learning_rate
        )
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(replay_buffer_size)
        
        # Training metrics
        self.training_steps = 0
        self.loss_history = []
        self.reward_history = []
        self.episode_rewards = []
        
    def select_action(self, state: np.ndarray, evaluate: bool = False) -> int:
        """
        Select action using epsilon-greedy policy
        
        Args:
            state: Current state
            evaluate: If True, use greedy policy (no exploration)
        
        Returns:
            Selected action
        """
        if not evaluate and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.online_network(state_tensor)
            action = q_values.argmax(dim=1).item()
        
        return action
    
    def store_transition(self, state: np.ndarray, action: int, reward: float,
                         next_state: np.ndarray, done: bool) -> None:
        """Store transition in replay buffer"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def train_step(self) -> Optional[float]:
        """
        Perform one training step
        
        Returns:
            Loss value if training occurred, None otherwise
        """
        if not self.replay_buffer.is_ready(self.batch_size):
            return None
        
        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).unsqueeze(1).to(self.device)
        rewards = torch.FloatTensor(rewards).unsqueeze(1).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).unsqueeze(1).to(self.device)
        
        # Current Q values
        current_q = self.online_network(states).gather(1, actions)
        
        # Target Q values
        with torch.no_grad():
            next_q = self.target_network(next_states).max(dim=1, keepdim=True)[0]
            target_q = rewards + (1 - dones) * self.gamma * next_q
        
        # Compute loss
        loss = F.smooth_l1_loss(current_q, target_q)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        self.training_steps += 1
        self.loss_history.append(loss.item())
        
        # Update target network
        if self.training_steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.online_network.state_dict())
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return loss.item()
    
    def train_episode(self, env, max_steps: int = 100) -> Tuple[float, float]:
        """
        Train agent for one episode
        
        Args:
            env: Gym environment
            max_steps: Maximum steps per episode
        
        Returns:
            Tuple of (total_reward, average_loss)
        """
        state, _ = env.reset()
        total_reward = 0
        episode_losses = []
        
        for _ in range(max_steps):
            action = self.select_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            
            self.store_transition(state, action, reward, next_state, done)
            
            loss = self.train_step()
            if loss is not None:
                episode_losses.append(loss)
            
            total_reward += reward
            state = next_state
            
            if done or truncated:
                break
        
        self.episode_rewards.append(total_reward)
        self.reward_history.append(total_reward)
        
        avg_loss = np.mean(episode_losses) if episode_losses else 0
        
        return total_reward, avg_loss
    
    def save(self, path: str) -> None:
        """Save agent state"""
        torch.save({
            'online_network_state_dict': self.online_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
            'loss_history': self.loss_history,
            'reward_history': self.reward_history,
            'state_dim': self.state_dim,
            'action_dim': self.action_dim,
            'hidden_dim': self.hidden_dim,
            'gamma': self.gamma,
            'use_dueling': self.use_dueling,
        }, path)
        print(f"DQN Agent saved to {path}")
    
    def load(self, path: str) -> None:
        """Load agent state"""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.online_network.load_state_dict(checkpoint['online_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.epsilon = checkpoint['epsilon']
        self.training_steps = checkpoint['training_steps']
        self.loss_history = checkpoint['loss_history']
        self.reward_history = checkpoint['reward_history']
        
        print(f"DQN Agent loaded from {path}")
    
    def evaluate(self, env, num_episodes: int = 10) -> Tuple[float, float]:
        """
        Evaluate agent performance
        
        Args:
            env: Gym environment
            num_episodes: Number of evaluation episodes
        
        Returns:
            Tuple of (mean_reward, accuracy)
        """
        total_rewards = []
        correct_decisions = 0
        total_decisions = 0
        
        for _ in range(num_episodes):
            state, _ = env.reset()
            episode_reward = 0
            
            while True:
                action = self.select_action(state, evaluate=True)
                next_state, reward, done, truncated, info = env.step(action)
                
                episode_reward += reward
                total_decisions += 1
                
                if info.get('true_label') is not None:
                    if action == info['true_label']:
                        correct_decisions += 1
                
                state = next_state
                
                if done or truncated:
                    break
            
            total_rewards.append(episode_reward)
        
        mean_reward = np.mean(total_rewards)
        accuracy = correct_decisions / max(total_decisions, 1)
        
        return mean_reward, accuracy
    
    def predict(self, state: np.ndarray) -> Tuple[int, float]:
        """
        Predict best action for a state
        
        Args:
            state: Input state
        
        Returns:
            Tuple of (action, max_q_value)
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.online_network(state_tensor)
            action = q_values.argmax(dim=1).item()
            max_q = q_values.max(dim=1)[0].item()
        
        return action, max_q
    
    def get_q_values(self, state: np.ndarray) -> np.ndarray:
        """
        Get Q-values for all actions
        
        Args:
            state: Input state
        
        Returns:
            Array of Q-values for each action
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.online_network(state_tensor)
        
        return q_values.cpu().numpy().flatten()
    
    def get_metrics(self) -> dict:
        """Get training metrics"""
        return {
            'epsilon': self.epsilon,
            'training_steps': self.training_steps,
            'avg_loss': np.mean(self.loss_history[-100:]) if self.loss_history else 0,
            'avg_reward': np.mean(self.reward_history[-100:]) if self.reward_history else 0,
            'buffer_size': len(self.replay_buffer),
            'episodes': len(self.episode_rewards),
        }


if __name__ == "__main__":
    # Test DQN Agent
    agent = DQNAgent(state_dim=8, action_dim=2)
    print(f"DQN Agent initialized successfully!")
    print(f"Online network: {agent.online_network}")
    print(f"Device: {agent.device}")
    print(f"Total parameters: {sum(p.numel() for p in agent.online_network.parameters())}")