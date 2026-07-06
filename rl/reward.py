"""
Reward Function for Reinforcement Learning in Crop Insurance
"""

import numpy as np
from typing import Dict, Optional


class RewardFunction:
    """
    Reward function for Crop Insurance Decision Making
    
    Comprehensive reward structure to guide the agent towards optimal decisions
    """
    
    def __init__(self):
        self.reward_history = []
        self.total_reward = 0
        
        # Reward weights
        self.weights = {
            'correct_prediction': 10.0,
            'wrong_prediction': -10.0,
            'false_positive': -15.0,
            'false_negative': -20.0,
            'risk_adjustment': 0.5,
            'tcn_alignment': 2.0,
            'confidence_bonus': 3.0,
        }
    
    def calculate_reward(self, action: int, true_label: Optional[int] = None, 
                         tcn_probability: float = 0.5, risk_score: float = 50.0) -> float:
        """
        Calculate reward for a given action
        
        Args:
            action: 0 (No Claim) or 1 (Claim)
            true_label: Ground truth label (if available)
            tcn_probability: TCN predicted probability
            risk_score: Risk score from data
        
        Returns:
            float: Reward value
        """
        reward = 0.0
        
        # Base reward based on correctness
        if true_label is not None:
            if action == true_label:
                reward += self.weights['correct_prediction']
            else:
                reward += self.weights['wrong_prediction']
                
                # Additional penalties for specific errors
                if action == 1 and true_label == 0:
                    reward += self.weights['false_positive']
                elif action == 0 and true_label == 1:
                    reward += self.weights['false_negative']
        
        # Risk-adjusted reward
        if risk_score is not None:
            risk_normalized = risk_score / 100.0
            # If risk is high, claiming is more justified
            risk_reward = risk_normalized if action == 1 else -risk_normalized
            reward += self.weights['risk_adjustment'] * risk_reward
        
        # Alignment with TCN prediction
        if tcn_probability is not None:
            # If TCN says claim is likely, reward claiming
            if action == 1 and tcn_probability > 0.5:
                reward += self.weights['tcn_alignment'] * (tcn_probability - 0.5)
            elif action == 0 and tcn_probability < 0.5:
                reward += self.weights['tcn_alignment'] * (0.5 - tcn_probability)
            else:
                reward -= self.weights['tcn_alignment'] * 0.5
        
        # Confidence bonus
        if tcn_probability is not None:
            confidence = abs(tcn_probability - 0.5) * 2  # 0 to 1
            if (action == 1 and tcn_probability > 0.5) or (action == 0 and tcn_probability < 0.5):
                reward += self.weights['confidence_bonus'] * confidence
        
        self.reward_history.append(reward)
        self.total_reward += reward
        
        return reward
    
    def get_reward_history(self):
        """Get reward history"""
        return self.reward_history
    
    def get_total_reward(self):
        """Get total cumulative reward"""
        return self.total_reward
    
    def reset(self):
        """Reset reward tracking"""
        self.reward_history = []
        self.total_reward = 0
    
    def get_metrics(self):
        """Get reward metrics"""
        if len(self.reward_history) == 0:
            return {'mean_reward': 0, 'std_reward': 0, 'total_reward': 0}
        
        return {
            'mean_reward': np.mean(self.reward_history),
            'std_reward': np.std(self.reward_history),
            'total_reward': self.total_reward,
            'min_reward': np.min(self.reward_history),
            'max_reward': np.max(self.reward_history),
            'count': len(self.reward_history)
        }


class RewardCalculator:
    """
    Utility class for calculating rewards with different strategies
    """
    
    @staticmethod
    def binary_reward(action, true_label):
        """Simple binary reward: +1 for correct, -1 for wrong"""
        if true_label is None:
            return 0
        return 1 if action == true_label else -1
    
    @staticmethod
    def weighted_reward(action, true_label, tcn_prob):
        """Weighted reward based on TCN confidence"""
        if true_label is None:
            return 0
        
        base_reward = 1 if action == true_label else -1
        
        # Weight by TCN confidence
        confidence = abs(tcn_prob - 0.5) * 2
        if (action == 1 and tcn_prob > 0.5) or (action == 0 and tcn_prob < 0.5):
            return base_reward * (1 + confidence)
        else:
            return base_reward
    
    @staticmethod
    def risk_adjusted_reward(action, true_label, risk_score, tcn_prob):
        """Risk-adjusted reward considering risk score and TCN probability"""
        if true_label is None:
            return 0
        
        base_reward = 1 if action == true_label else -1
        
        # Risk adjustment
        risk_norm = risk_score / 100.0
        if action == 1:
            risk_adjust = risk_norm * 0.5
        else:
            risk_adjust = -risk_norm * 0.5
        
        # TCN adjustment
        if tcn_prob is not None:
            if (action == 1 and tcn_prob > 0.5) or (action == 0 and tcn_prob < 0.5):
                tcn_adjust = abs(tcn_prob - 0.5) * 0.3
            else:
                tcn_adjust = -abs(tcn_prob - 0.5) * 0.3
        else:
            tcn_adjust = 0
        
        return base_reward + risk_adjust + tcn_adjust


if __name__ == "__main__":
    # Test reward function
    reward_fn = RewardFunction()
    
    # Test different scenarios
    scenarios = [
        (1, 1, 0.9, 80),  # Correct claim, high TCN prob, high risk
        (0, 1, 0.9, 80),  # Incorrect (FN), high TCN prob, high risk
        (1, 0, 0.2, 20),  # Incorrect (FP), low TCN prob, low risk
        (0, 0, 0.2, 20),  # Correct no claim, low TCN prob, low risk
        (1, 1, 0.6, 50),  # Correct claim, medium TCN prob, medium risk
        (0, 0, 0.4, 50),  # Correct no claim, medium TCN prob, medium risk
    ]
    
    print("Testing Reward Function:")
    print("-" * 60)
    print(f"{'Action':<8} {'True':<8} {'TCN Prob':<10} {'Risk':<8} {'Reward':<10}")
    print("-" * 60)
    
    for action, true_label, tcn_prob, risk in scenarios:
        reward = reward_fn.calculate_reward(action, true_label, tcn_prob, risk)
        print(f"{action:<8} {true_label:<8} {tcn_prob:<10.2f} {risk:<8} {reward:<10.2f}")
    
    print("-" * 60)
    print(f"Total Reward: {reward_fn.get_total_reward():.2f}")
    print(f"Reward Metrics: {reward_fn.get_metrics()}")