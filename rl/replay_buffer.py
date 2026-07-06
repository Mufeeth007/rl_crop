"""
Replay Buffer for Deep Q-Network
"""

import numpy as np
import random
from collections import deque
from typing import Tuple, List, Optional


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN Training
    
    Stores transitions (state, action, reward, next_state, done)
    and samples random batches for training
    """
    
    def __init__(self, capacity: int = 100000):
        """
        Initialize replay buffer
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.position = 0
        
    def push(self, state: np.ndarray, action: int, reward: float, 
             next_state: np.ndarray, done: bool) -> None:
        """
        Store a transition in the buffer
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a random batch of transitions
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        
        states = np.array([transition[0] for transition in batch])
        actions = np.array([transition[1] for transition in batch])
        rewards = np.array([transition[2] for transition in batch])
        next_states = np.array([transition[3] for transition in batch])
        dones = np.array([transition[4] for transition in batch])
        
        return states, actions, rewards, next_states, dones
    
    def sample_sequences(self, batch_size: int, sequence_length: int) -> Tuple:
        """
        Sample sequences of transitions for RNN-based DQN
        
        Args:
            batch_size: Number of sequences to sample
            sequence_length: Length of each sequence
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        if len(self.buffer) < sequence_length:
            return self.sample(batch_size)
        
        sequences = []
        for _ in range(batch_size):
            start_idx = random.randint(0, len(self.buffer) - sequence_length)
            sequence = list(self.buffer)[start_idx:start_idx + sequence_length]
            sequences.append(sequence)
        
        states = np.array([[s[0] for s in seq] for seq in sequences])
        actions = np.array([[s[1] for s in seq] for seq in sequences])
        rewards = np.array([[s[2] for s in seq] for seq in sequences])
        next_states = np.array([[s[3] for s in seq] for seq in sequences])
        dones = np.array([[s[4] for s in seq] for seq in sequences])
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self) -> int:
        """Return current buffer size"""
        return len(self.buffer)
    
    def clear(self) -> None:
        """Clear the buffer"""
        self.buffer.clear()
    
    def is_ready(self, batch_size: int) -> bool:
        """Check if buffer has enough samples for a batch"""
        return len(self.buffer) >= batch_size


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer
    
    Samples transitions with priority based on TD-error
    """
    
    def __init__(self, capacity: int = 100000, alpha: float = 0.6, beta: float = 0.4):
        """
        Initialize prioritized replay buffer
        
        Args:
            capacity: Maximum number of transitions to store
            alpha: How much prioritization to use (0 = uniform, 1 = full priority)
            beta: Importance sampling correction
        """
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
    
    def push(self, state: np.ndarray, action: int, reward: float,
             next_state: np.ndarray, done: bool, priority: float = 1.0) -> None:
        """
        Store a transition with priority
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode ended
            priority: Priority of this transition
        """
        if self.size < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
        
        self.priorities[self.position] = max(priority, 1e-6)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)
    
    def sample(self, batch_size: int) -> Tuple:
        """
        Sample a batch based on priorities
        
        Args:
            batch_size: Number of transitions to sample
        
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if self.size == 0:
            return None
        
        # Calculate sampling probabilities
        probs = self.priorities[:self.size] ** self.alpha
        probs /= probs.sum()
        
        # Sample indices
        indices = np.random.choice(self.size, batch_size, p=probs)
        
        # Calculate importance sampling weights
        total = self.size
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # Get transitions
        batch = [self.buffer[idx] for idx in indices]
        
        states = np.array([t[0] for t in batch])
        actions = np.array([t[1] for t in batch])
        rewards = np.array([t[2] for t in batch])
        next_states = np.array([t[3] for t in batch])
        dones = np.array([t[4] for t in batch])
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray) -> None:
        """
        Update priorities based on TD-errors
        
        Args:
            indices: Indices of transitions to update
            td_errors: TD-errors for each transition
        """
        for idx, td_error in zip(indices, td_errors):
            self.priorities[idx] = max(abs(td_error), 1e-6)
    
    def __len__(self) -> int:
        return self.size
    
    def is_ready(self, batch_size: int) -> bool:
        return self.size >= batch_size


if __name__ == "__main__":
    # Test replay buffer
    buffer = ReplayBuffer(capacity=100)
    
    # Add some transitions
    for i in range(50):
        state = np.random.randn(8)
        action = np.random.randint(0, 2)
        reward = np.random.randn()
        next_state = np.random.randn(8)
        done = i % 10 == 0
        
        buffer.push(state, action, reward, next_state, done)
    
    print(f"Buffer size: {len(buffer)}")
    
    # Sample a batch
    states, actions, rewards, next_states, dones = buffer.sample(10)
    
    print(f"States shape: {states.shape}")
    print(f"Actions shape: {actions.shape}")
    print(f"Rewards shape: {rewards.shape}")
    print(f"Next states shape: {next_states.shape}")
    print(f"Dones shape: {dones.shape}")