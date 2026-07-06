"""
Inference Module for DQN Agent with TCN Predictions
"""

import torch
import numpy as np
import pandas as pd
import json
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DQN_MODEL_PATH, DQN_CONFIG
from rl.dqn_agent import DQNAgent


class DQNInference:
    """DQN Inference for making decisions based on TCN predictions"""
    
    def __init__(self, state_dim=8, action_dim=2):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.agent = None
        self.is_loaded = False
        
    def load_agent(self):
        """Load trained DQN agent"""
        self.agent = DQNAgent(
            state_dim=self.state_dim,
            action_dim=self.action_dim
        )
        if os.path.exists(DQN_MODEL_PATH):
            self.agent.load(DQN_MODEL_PATH)
            self.is_loaded = True
            print("DQN Agent loaded successfully!")
        else:
            print("Warning: DQN model not found. Using random decisions.")
            self.is_loaded = False
        return self
    
    def make_decision(self, state: np.ndarray) -> dict:
        """
        Make decision based on state
        
        Args:
            state: Input state array
        
        Returns:
            Dict with decision details
        """
        if not self.is_loaded:
            self.load_agent()
        
        if self.is_loaded and self.agent is not None:
            # Use trained agent
            action, q_value = self.agent.predict(state)
            q_values = self.agent.get_q_values(state)
        else:
            # Fallback to random
            action = np.random.randint(0, self.action_dim)
            q_value = 0.5
            q_values = [0.5, 0.5]
        
        return {
            'action': int(action),
            'decision': 'Claim' if action == 1 else 'No Claim',
            'q_value': float(q_value),
            'q_values': q_values.tolist() if isinstance(q_values, np.ndarray) else q_values,
            'confidence': self._calculate_confidence(q_values)
        }
    
    def _calculate_confidence(self, q_values):
        """Calculate confidence based on Q-value difference"""
        if isinstance(q_values, list) or isinstance(q_values, np.ndarray):
            if len(q_values) >= 2:
                diff = abs(q_values[0] - q_values[1])
                # Normalize confidence (0 to 1)
                return min(diff / 10.0, 1.0)
        return 0.5
    
    def make_decision_from_tcn(self, tcn_result: dict, state_features: dict = None) -> dict:
        """
        Make decision based on TCN prediction result
        
        Args:
            tcn_result: TCN prediction result
            state_features: Additional state features
        
        Returns:
            Decision result
        """
        # Build state from TCN result and features
        state = self._build_state(tcn_result, state_features)
        
        # Make decision
        decision = self.make_decision(state)
        
        # Add TCN information
        decision['tcn_claim_probability'] = tcn_result.get('claim_probability', 0.5)
        decision['tcn_prediction'] = tcn_result.get('tcn_prediction', 'Unknown')
        
        # Add farmer info
        if 'farmer_id' in tcn_result:
            decision['farmer_id'] = tcn_result['farmer_id']
        if 'date' in tcn_result:
            decision['date'] = tcn_result['date']
        
        return decision
    
    def _build_state(self, tcn_result: dict, state_features: dict = None) -> np.ndarray:
        """
        Build state vector from TCN result and features
        
        State composition:
        - Normalized rainfall, temperature, humidity
        - Encoded crop type, district
        - Normalized area
        - TCN probability
        - Normalized risk score
        """
        state = []
        
        # Extract from TCN result
        tcn_prob = tcn_result.get('claim_probability', 0.5)
        
        # Extract from features or use defaults
        if state_features:
            rainfall = state_features.get('Rainfall_mm', 25)
            temperature = state_features.get('Temperature_C', 25)
            humidity = state_features.get('Humidity', 60)
            crop_type = state_features.get('Crop_Type', 'Unknown')
            district = state_features.get('District', 'Unknown')
            area = state_features.get('Land_Area_Hectare', 10)
            risk_score = state_features.get('Risk_Score', 50)
        else:
            # Use defaults
            rainfall = 25
            temperature = 25
            humidity = 60
            crop_type = 'Unknown'
            district = 'Unknown'
            area = 10
            risk_score = 50
        
        # Normalize features
        rainfall_norm = rainfall / 50.0
        temperature_norm = temperature / 50.0
        humidity_norm = humidity / 100.0
        
        # Encode categorical (simplified)
        crop_encoded = hash(crop_type) % 100 / 100.0
        district_encoded = hash(district) % 100 / 100.0
        
        # Normalize area
        area_norm = min(area / 20.0, 1.0)
        
        # Normalize risk score
        risk_norm = risk_score / 100.0
        
        state = [
            rainfall_norm,
            temperature_norm,
            humidity_norm,
            crop_encoded,
            district_encoded,
            area_norm,
            tcn_prob,
            risk_norm
        ]
        
        return np.array(state, dtype=np.float32)


def run_inference(tcn_result: dict, state_features: dict = None) -> dict:
    """
    Run DQN inference on TCN result
    
    Args:
        tcn_result: TCN prediction result
        state_features: Additional state features
    
    Returns:
        Final decision
    """
    inference = DQNInference()
    inference.load_agent()
    return inference.make_decision_from_tcn(tcn_result, state_features)


if __name__ == "__main__":
    # Test with sample data
    sample_tcn_result = {
        'farmer_id': 'Farmer_9999',
        'claim_probability': 0.85,
        'tcn_prediction': 'Claim',
        'confidence_level': 'High'
    }
    
    sample_features = {
        'Rainfall_mm': 8.2,
        'Temperature_C': 28.5,
        'Humidity': 65.0,
        'Crop_Type': 'Rice',
        'District': 'District_D',
        'Land_Area_Hectare': 4.49,
        'Risk_Score': 50.0
    }
    
    inference = DQNInference()
    inference.load_agent()
    
    decision = inference.make_decision_from_tcn(sample_tcn_result, sample_features)
    
    print("\n" + "=" * 60)
    print("DQN FINAL DECISION")
    print("=" * 60)
    print(f"Farmer ID: {decision.get('farmer_id', 'N/A')}")
    print(f"TCN Claim Probability: {decision.get('tcn_claim_probability', 0):.4f}")
    print(f"TCN Prediction: {decision.get('tcn_prediction', 'N/A')}")
    print(f"DQN Decision: {decision.get('decision', 'Unknown')}")
    print(f"Confidence: {decision.get('confidence', 0):.2%}")
    print(f"Q-Values: {decision.get('q_values', [])}")
    print("=" * 60)