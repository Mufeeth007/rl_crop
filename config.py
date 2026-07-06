"""
Configuration file for Crop Insurance Prediction System
"""

import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PREPROCESSING_DIR = BASE_DIR / "preprocessing"
TCN_DIR = BASE_DIR / "tcn"
RL_DIR = BASE_DIR / "rl"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Create directories if they don't exist
for dir_path in [DATA_DIR, PREPROCESSING_DIR, TCN_DIR, RL_DIR, MODELS_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data paths
HISTORICAL_DATA_PATH = DATA_DIR / "historical_dataset.csv"
SAMPLE_LIVE_DATA_PATH = DATA_DIR / "sample_live_data.json"

# Preprocessing paths
ENCODER_PATH = PREPROCESSING_DIR / "encoder.pkl"
SCALER_PATH = PREPROCESSING_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = PREPROCESSING_DIR / "feature_columns.pkl"

# Model paths
TCN_MODEL_PATH = MODELS_DIR / "tcn_model_best.pth"
DQN_MODEL_PATH = MODELS_DIR / "dqn_model_best.pth"

# Results paths
TCN_PREDICTIONS_PATH = RESULTS_DIR / "tcn_predictions.json"
FINAL_DECISION_PATH = RESULTS_DIR / "final_decision.json"
METRICS_PATH = RESULTS_DIR / "metrics.json"
REWARD_CURVE_PATH = RESULTS_DIR / "reward_curve.png"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
LOSS_CURVE_PATH = RESULTS_DIR / "loss_curve.png"
ROC_CURVE_PATH = RESULTS_DIR / "roc_curve.png"

# TCN Model Parameters
TCN_CONFIG = {
    "input_dim": None,  # Will be set after preprocessing
    "num_channels": [64, 64, 64, 64],
    "kernel_size": 3,
    "dropout": 0.2,
    "num_layers": 4,
    "sequence_length": 10,
    "learning_rate": 0.001,
    "batch_size": 64,
    "num_epochs": 100,
    "patience": 10,
}

# DQN Parameters
DQN_CONFIG = {
    "state_dim": 8,
    "action_dim": 2,
    "hidden_dim": 256,
    "learning_rate": 0.0005,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.01,
    "epsilon_decay": 0.995,
    "batch_size": 64,
    "replay_buffer_size": 100000,
    "target_update_freq": 10,
    "num_episodes": 500,
}

# Training splits
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15
TEST_SPLIT = 0.15

# Random seed for reproducibility
RANDOM_SEED = 42

# Features to use for modeling
CATEGORICAL_FEATURES = ['State', 'District', 'Crop_Type']
NUMERICAL_FEATURES = [
    'Land_Area_Hectare', 'Soil_Moisture', 'Rainfall_mm', 'Temperature_C',
    'Humidity', 'NDVI_Index', 'Previous_Yield', 'Pest_Attack_Score',
    'Water_Stress_Index', 'Insurance_Coverage', 'Historical_Claim_Count',
    'Risk_Score', 'Expected_Yield'
]
TARGET_COLUMN = 'Claim_Status'