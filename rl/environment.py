"""
Reinforcement Learning Environment for Crop Insurance Decision Making
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional


class CropInsuranceEnv(gym.Env):
    """
    Custom Gym Environment for Crop Insurance Decision Making
    
    State includes:
    - Rainfall
    - Temperature
    - Humidity
    - Crop Type (encoded)
    - District (encoded)
    - Area
    - TCN Claim Probability
    - Risk Score
    
    Actions:
    - 0: No Claim
    - 1: Claim
    """
    
    def __init__(self, data=None, state_dim=8, max_steps=100):
        super(CropInsuranceEnv, self).__init__()
        
        # State dimensions
        self.state_dim = state_dim
        
        # Action space: 0 = No Claim, 1 = Claim
        self.action_space = spaces.Discrete(2)
        
        # Observation space: continuous features
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )
        
        # Data for episodes
        self.data = data
        self.current_step = 0
        self.max_steps = max_steps
        self.state = None
        
        # Metrics tracking
        self.total_reward = 0
        self.correct_decisions = 0
        self.total_decisions = 0
        
        # Feature names for reference
        self.feature_names = [
            'rainfall', 'temperature', 'humidity', 
            'crop_type', 'district', 'area', 
            'tcn_probability', 'risk_score'
        ]
    
    def reset(self, seed=None, options=None):
        """Reset the environment to initial state"""
        super().reset(seed=seed)
        
        self.current_step = 0
        self.total_reward = 0
        self.correct_decisions = 0
        self.total_decisions = 0
        
        # Generate initial random state if no data provided
        if self.data is None or len(self.data) == 0:
            self.state = self._generate_random_state()
        else:
            # Use first data point
            if isinstance(self.data, pd.DataFrame):
                first_row = self.data.iloc[0]
            else:
                first_row = self.data[0] if isinstance(self.data, list) else self.data
            
            self.state = self._extract_state(first_row)
        
        return np.array(self.state, dtype=np.float32), {}
    
    def _extract_state(self, data_point):
        """Extract state from data point"""
        state = []
        
        # Map data keys to features
        rainfall = data_point.get('Rainfall_mm', 0)
        temperature = data_point.get('Temperature_C', 0)
        humidity = data_point.get('Humidity', 0)
        crop_type = data_point.get('Crop_Type', 'Unknown')
        district = data_point.get('District', 'Unknown')
        area = data_point.get('Land_Area_Hectare', 0)
        tcn_prob = data_point.get('tcn_probability', 0.5)
        risk_score = data_point.get('Risk_Score', 50)
        
        # Encode categorical variables (simplified)
        crop_encoded = hash(str(crop_type)) % 100 / 100.0
        district_encoded = hash(str(district)) % 100 / 100.0
        
        # Normalize area (assuming max area ~20 hectares)
        area_normalized = min(area / 20.0, 1.0)
        
        # Normalize risk score (assuming range 0-100)
        risk_normalized = risk_score / 100.0
        
        state = [
            min(rainfall / 50.0, 1.0),  # Normalize rainfall
            min(temperature / 50.0, 1.0),  # Normalize temperature
            min(humidity / 100.0, 1.0),  # Normalize humidity
            crop_encoded,
            district_encoded,
            area_normalized,
            min(tcn_prob, 1.0),
            min(risk_normalized, 1.0)
        ]
        
        return state
    
    def _generate_random_state(self):
        """Generate random state for exploration"""
        return [
            np.random.uniform(0, 1),  # rainfall
            np.random.uniform(0, 1),  # temperature
            np.random.uniform(0, 1),  # humidity
            np.random.uniform(0, 1),  # crop_type
            np.random.uniform(0, 1),  # district
            np.random.uniform(0, 1),  # area
            np.random.uniform(0, 1),  # tcn_probability
            np.random.uniform(0, 1),  # risk_score
        ]
    
    def step(self, action):
        """
        Execute one step in the environment
        
        Args:
            action: 0 (No Claim) or 1 (Claim)
        
        Returns:
            next_state, reward, done, truncated, info
        """
        self.current_step += 1
        self.total_decisions += 1
        
        # Get true label (if available in data)
        true_label = None
        if self.data is not None and len(self.data) > 0:
            if isinstance(self.data, pd.DataFrame):
                if self.current_step <= len(self.data):
                    row_idx = min(self.current_step - 1, len(self.data) - 1)
                    row = self.data.iloc[row_idx]
                    true_label = row.get('Claim_Status')
                    if true_label is None:
                        true_label = row.get('claim_status')
            elif isinstance(self.data, list):
                if self.current_step - 1 < len(self.data):
                    row = self.data[self.current_step - 1]
                    true_label = row.get('Claim_Status')
                    if true_label is None:
                        true_label = row.get('claim_status')
        
        # Calculate reward based on action and true label
        reward = self._calculate_reward(action, true_label)
        self.total_reward += reward
        
        # Update metrics
        if true_label is not None:
            if action == true_label:
                self.correct_decisions += 1
        
        # Get next state
        if self.data is not None and len(self.data) > 0 and self.current_step < len(self.data):
            if isinstance(self.data, pd.DataFrame):
                next_row = self.data.iloc[min(self.current_step, len(self.data) - 1)]
            else:
                next_row = self.data[min(self.current_step, len(self.data) - 1)]
            next_state = self._extract_state(next_row)
        else:
            # Generate random next state
            next_state = self._generate_random_state()
        
        self.state = next_state
        
        # Check if episode is done
        done = self.current_step >= self.max_steps
        
        # Check if data is exhausted
        if self.data is not None and len(self.data) > 0:
            if isinstance(self.data, pd.DataFrame):
                done = done or self.current_step >= len(self.data)
            elif isinstance(self.data, list):
                done = done or self.current_step >= len(self.data)
        
        info = {
            'step': self.current_step,
            'total_reward': self.total_reward,
            'accuracy': self.correct_decisions / max(self.total_decisions, 1),
            'true_label': true_label,
            'action_taken': action
        }
        
        return np.array(next_state, dtype=np.float32), reward, done, False, info
    
    def _calculate_reward(self, action, true_label):
        """
        Calculate reward based on action and true label
        
        Reward Structure:
        - Correct Prediction: +10
        - Wrong Prediction: -10
        - False Positive (Claim when No Claim): -15
        - False Negative (No Claim when Claim): -20
        """
        if true_label is None:
            # If no true label, use TCN probability to guide
            tcn_prob = self.state[6] if len(self.state) > 6 else 0.5
            # Small reward for aligning with TCN prediction
            if action == 1 and tcn_prob > 0.5:
                return 1.0
            elif action == 0 and tcn_prob < 0.5:
                return 1.0
            return 0.0
        
        if action == true_label:
            return 10.0
        else:
            # False Negative (action=0, true=1) is worse
            if action == 0 and true_label == 1:
                return -20.0
            # False Positive (action=1, true=0)
            elif action == 1 and true_label == 0:
                return -15.0
            # Other wrong predictions
            return -10.0
    
    def render(self, mode='human'):
        """Render the environment state"""
        print(f"Step: {self.current_step}")
        print(f"State: {self.state}")
        print(f"Total Reward: {self.total_reward}")
        print(f"Accuracy: {self.correct_decisions / max(self.total_decisions, 1):.2%}")
        print("-" * 40)


def create_environment(data=None, state_dim=8, max_steps=100):
    """
    Create and configure the Crop Insurance Environment
    
    Args:
        data: Dataset for the environment (DataFrame or list of dicts)
        state_dim: State dimension
        max_steps: Maximum steps per episode
    
    Returns:
        Configured environment
    """
    env = CropInsuranceEnv(data=data, state_dim=state_dim, max_steps=max_steps)
    return env


if __name__ == "__main__":
    # Test the environment
    env = create_environment(state_dim=8, max_steps=20)
    obs, info = env.reset()
    
    for i in range(20):
        action = env.action_space.sample()
        obs, reward, done, truncated, info = env.step(action)
        print(f"Step {i+1}: Action={action}, Reward={reward}, Done={done}")
        
        if done:
            break
    
    print(f"Total Reward: {info.get('total_reward', 0)}")
    print(f"Accuracy: {info.get('accuracy', 0):.2%}")