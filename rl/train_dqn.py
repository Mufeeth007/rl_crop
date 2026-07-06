"""
Training script for Deep Q-Network (DQN) Agent
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import random
from tqdm import tqdm
import sys
import os
import pickle

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    DQN_CONFIG, DQN_MODEL_PATH, REWARD_CURVE_PATH, 
    RESULTS_DIR, METRICS_PATH, RANDOM_SEED,
    HISTORICAL_DATA_PATH, TCN_PREDICTIONS_PATH
)
from preprocessing.preprocess import DataPreprocessor
from rl.environment import create_environment
from rl.dqn_agent import DQNAgent


def load_tcn_predictions():
    """Load TCN predictions for training data"""
    if os.path.exists(TCN_PREDICTIONS_PATH):
        with open(TCN_PREDICTIONS_PATH, 'r') as f:
            data = json.load(f)
        predictions = data.get('test_predictions', [])
        return predictions
    return None


def prepare_data_for_rl():
    """Prepare data for RL environment"""
    # Load historical data
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data()
    
    # Load TCN predictions if available
    tcn_predictions = load_tcn_predictions()
    
    # Prepare data with TCN probabilities
    if tcn_predictions:
        df_copy = df.copy()
        df_copy['tcn_probability'] = 0.5
        df_copy['claim_status'] = df_copy['Claim_Status']
        
        # For matched rows, update TCN probability
        for i, (idx, row) in enumerate(df_copy.iterrows()):
            if i < len(tcn_predictions):
                df_copy.loc[idx, 'tcn_probability'] = tcn_predictions[i].get('probability', 0.5)
        
        # Ensure all columns are present
        required_cols = [
            'Rainfall_mm', 'Temperature_C', 'Humidity', 
            'Crop_Type', 'District', 'Land_Area_Hectare',
            'Risk_Score', 'tcn_probability', 'claim_status'
        ]
        
        # Add missing columns
        for col in required_cols:
            if col not in df_copy.columns:
                df_copy[col] = 0.5 if col == 'tcn_probability' else 0
        
        # Select only required columns
        available_cols = [col for col in required_cols if col in df_copy.columns]
        return df_copy[available_cols]
    else:
        # Create simulated data for training
        print("TCN predictions not available. Using simulated data for RL training.")
        n_samples = 5000
        
        data = {
            'Rainfall_mm': np.random.uniform(0, 50, n_samples),
            'Temperature_C': np.random.uniform(15, 40, n_samples),
            'Humidity': np.random.uniform(30, 90, n_samples),
            'Crop_Type': np.random.choice(['Rice', 'Wheat', 'Corn', 'Cotton', 'Soybean'], n_samples),
            'District': np.random.choice(['District_A', 'District_B', 'District_C', 'District_D', 'District_E'], n_samples),
            'Land_Area_Hectare': np.random.uniform(1, 20, n_samples),
            'Risk_Score': np.random.uniform(10, 90, n_samples),
            'tcn_probability': np.random.uniform(0.1, 0.9, n_samples),
            'claim_status': np.random.randint(0, 2, n_samples)
        }
        
        return pd.DataFrame(data)


def train_dqn():
    """Train DQN Agent"""
    print("=" * 60)
    print("TRAINING DQN AGENT FOR CROP INSURANCE DECISION MAKING")
    print("=" * 60)
    
    # Set random seeds
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    random.seed(RANDOM_SEED)
    
    # Prepare data
    data = prepare_data_for_rl()
    print(f"Data prepared with {len(data)} samples")
    
    # Create environment with data
    env = create_environment(data=data, state_dim=8, max_steps=100)
    
    # Initialize DQN Agent
    agent = DQNAgent(
        state_dim=DQN_CONFIG['state_dim'],
        action_dim=DQN_CONFIG['action_dim'],
        hidden_dim=DQN_CONFIG['hidden_dim'],
        learning_rate=DQN_CONFIG['learning_rate'],
        gamma=DQN_CONFIG['gamma'],
        epsilon_start=DQN_CONFIG['epsilon_start'],
        epsilon_end=DQN_CONFIG['epsilon_end'],
        epsilon_decay=DQN_CONFIG['epsilon_decay'],
        replay_buffer_size=DQN_CONFIG['replay_buffer_size'],
        batch_size=DQN_CONFIG['batch_size'],
        target_update_freq=DQN_CONFIG['target_update_freq'],
        use_dueling=True
    )
    
    print(f"DQN Agent initialized on {agent.device}")
    print(f"Total parameters: {sum(p.numel() for p in agent.online_network.parameters())}")
    
    # Training loop
    episode_rewards = []
    episode_losses = []
    episode_accuracies = []
    best_avg_reward = -float('inf')
    
    print("\n" + "-" * 60)
    print(f"Training for {DQN_CONFIG['num_episodes']} episodes...")
    print("-" * 60)
    
    for episode in tqdm(range(DQN_CONFIG['num_episodes']), desc="Training Episodes"):
        total_reward, avg_loss = agent.train_episode(env, max_steps=100)
        episode_rewards.append(total_reward)
        episode_losses.append(avg_loss)
        
        # Evaluate every 10 episodes
        if (episode + 1) % 10 == 0:
            mean_reward, accuracy = agent.evaluate(env, num_episodes=5)
            episode_accuracies.append(accuracy)
            
            print(f"Episode {episode+1}: Reward={total_reward:.2f}, "
                  f"Loss={avg_loss:.4f}, Epsilon={agent.epsilon:.3f}, "
                  f"Accuracy={accuracy:.2%}")
            
            # Save best model
            if mean_reward > best_avg_reward:
                best_avg_reward = mean_reward
                agent.save(DQN_MODEL_PATH)
    
    # Load best model
    if os.path.exists(DQN_MODEL_PATH):
        agent.load(DQN_MODEL_PATH)
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION OF DQN AGENT")
    print("=" * 60)
    
    mean_reward, accuracy = agent.evaluate(env, num_episodes=20)
    print(f"Mean Reward: {mean_reward:.2f}")
    print(f"Accuracy: {accuracy:.2%}")
    
    # Save training metrics
    metrics = {
        'mean_reward': float(mean_reward),
        'accuracy': float(accuracy),
        'total_episodes': DQN_CONFIG['num_episodes'],
        'final_epsilon': float(agent.epsilon),
        'training_steps': agent.training_steps,
        'best_reward': float(best_avg_reward),
    }
    
    # Load existing metrics if available
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            all_metrics = json.load(f)
    else:
        all_metrics = {}
    
    all_metrics['dqn_metrics'] = metrics
    all_metrics['training_history'] = {
        'episode_rewards': episode_rewards,
        'episode_losses': episode_losses,
        'episode_accuracies': episode_accuracies
    }
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    
    # Plot reward curve
    plt.figure(figsize=(15, 10))
    
    # Reward plot
    plt.subplot(2, 2, 1)
    plt.plot(episode_rewards, alpha=0.6, label='Reward')
    if len(episode_rewards) > 10:
        plt.plot(pd.Series(episode_rewards).rolling(10).mean(), 
                 label='Rolling Average (10)', color='red', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Total Reward')
    plt.title('Episode Rewards')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Loss plot
    plt.subplot(2, 2, 2)
    plt.plot(episode_losses, alpha=0.6, label='Loss')
    if len(episode_losses) > 10:
        plt.plot(pd.Series(episode_losses).rolling(10).mean(), 
                 label='Rolling Average (10)', color='red', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Accuracy plot
    plt.subplot(2, 2, 3)
    if episode_accuracies:
        plt.plot(episode_accuracies, 'o-', label='Accuracy')
    plt.xlabel('Episode (every 10)')
    plt.ylabel('Accuracy')
    plt.title('Evaluation Accuracy')
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Epsilon decay
    plt.subplot(2, 2, 4)
    epsilons = [DQN_CONFIG['epsilon_start'] * (DQN_CONFIG['epsilon_decay'] ** i) 
                for i in range(DQN_CONFIG['num_episodes'])]
    plt.plot(epsilons, label='Epsilon')
    plt.xlabel('Episode')
    plt.ylabel('Epsilon')
    plt.title('Exploration Rate Decay')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(REWARD_CURVE_PATH), exist_ok=True)
    plt.savefig(REWARD_CURVE_PATH, dpi=300)
    plt.close()
    print(f"Reward curve saved to {REWARD_CURVE_PATH}")
    
    print("\n" + "=" * 60)
    print("DQN TRAINING COMPLETE!")
    print("=" * 60)
    
    return agent, env, metrics


def test_dqn():
    """Test DQN Agent with environment"""
    print("Testing DQN Agent...")
    
    # Create environment
    data = prepare_data_for_rl()
    env = create_environment(data=data, state_dim=8, max_steps=100)
    
    # Load agent
    agent = DQNAgent(
        state_dim=DQN_CONFIG['state_dim'],
        action_dim=DQN_CONFIG['action_dim']
    )
    agent.load(DQN_MODEL_PATH)
    
    # Evaluate
    mean_reward, accuracy = agent.evaluate(env, num_episodes=10)
    print(f"Test Results:")
    print(f"  Mean Reward: {mean_reward:.2f}")
    print(f"  Accuracy: {accuracy:.2%}")
    
    return agent


if __name__ == "__main__":
    train_dqn()