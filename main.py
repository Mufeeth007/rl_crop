"""
Main Application for Crop Insurance Prediction and Decision Support System
"""

import os
import sys
import json
import argparse
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add current directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

print(f"Python path: {sys.path}")
print(f"Current directory: {current_dir}")

# Try to import modules with error handling
try:
    from config import (
        HISTORICAL_DATA_PATH, SAMPLE_LIVE_DATA_PATH,
        TCN_MODEL_PATH, DQN_MODEL_PATH,
        TCN_PREDICTIONS_PATH, FINAL_DECISION_PATH,
        RESULTS_DIR, RANDOM_SEED
    )
    print("Config imported successfully")
except ImportError as e:
    print(f"Error importing config: {e}")
    sys.exit(1)

try:
    from preprocessing.preprocess import DataPreprocessor, preprocess_historical_data
    print("Preprocessing imported successfully")
except ImportError as e:
    print(f"Error importing preprocessing: {e}")
    print("Make sure preprocessing/__init__.py exists")
    sys.exit(1)

try:
    from tcn.model import TCNModel
    from tcn.train_tcn import train_tcn
    from tcn.predict_tcn import TCNPredictor, predict_live_data
    print("TCN modules imported successfully")
except ImportError as e:
    print(f"Error importing TCN modules: {e}")
    print("Make sure tcn/__init__.py exists and all files are present")
    sys.exit(1)

try:
    from rl.train_dqn import train_dqn
    from rl.inference import DQNInference, run_inference
    print("RL modules imported successfully")
except ImportError as e:
    print(f"Error importing RL modules: {e}")
    print("Make sure rl/__init__.py exists and all files are present")
    sys.exit(1)


def setup():
    """Setup the project environment"""
    print("=" * 60)
    print("CROP INSURANCE PREDICTION AND DECISION SUPPORT SYSTEM")
    print("=" * 60)
    
    # Create directories
    for dir_path in [RESULTS_DIR, TCN_MODEL_PATH.parent, DQN_MODEL_PATH.parent]:
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_path}")
    
    # Create sample data if it doesn't exist
    if not SAMPLE_LIVE_DATA_PATH.exists():
        sample_data = {
            "Farmer_ID": "Farmer_9999",
            "Date": "2025-07-15",
            "State": "Indiana",
            "District": "District_D",
            "Crop_Type": "Rice",
            "Land_Area_Hectare": 4.49,
            "Soil_Moisture": 42.5,
            "Rainfall_mm": 8.2,
            "Temperature_C": 28.5,
            "Humidity": 65.0,
            "NDVI_Index": 0.31,
            "Previous_Yield": 1.8,
            "Pest_Attack_Score": 10.5,
            "Water_Stress_Index": 42.0,
            "Insurance_Coverage": 0.7,
            "Historical_Claim_Count": 0,
            "Risk_Score": 50.0,
            "Expected_Yield": 1.6
        }
        with open(SAMPLE_LIVE_DATA_PATH, 'w') as f:
            json.dump(sample_data, f, indent=2)
        print(f"Sample data created at {SAMPLE_LIVE_DATA_PATH}")
    
    print("\nProject setup complete!")
    print(f"Data directory: {HISTORICAL_DATA_PATH.parent}")
    print(f"Models directory: {TCN_MODEL_PATH.parent}")
    print(f"Results directory: {RESULTS_DIR}")
    print("=" * 60)


def check_requirements():
    """Check if all required packages are installed"""
    required_packages = {
        'torch': 'torch',
        'numpy': 'numpy',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'gymnasium': 'gymnasium',
        'tqdm': 'tqdm'
    }
    
    missing = []
    for package, install_name in required_packages.items():
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            print(f"✗ {package} (install: pip install {install_name})")
            missing.append(install_name)
    
    if missing:
        print(f"\nMissing packages: {missing}")
        print("Please install using: pip install " + " ".join(missing))
        return False
    
    print("\nAll required packages are installed!")
    return True


def train_full_system():
    """Train both TCN and DQN models"""
    print("\n" + "=" * 60)
    print("TRAINING FULL SYSTEM")
    print("=" * 60)
    
    # Check if historical data exists
    if not HISTORICAL_DATA_PATH.exists():
        print(f"Error: Historical data not found at {HISTORICAL_DATA_PATH}")
        print("Please place your dataset in the data/ folder")
        return None, None
    
    # Step 1: Train TCN
    print("\n[1/2] Training TCN Model...")
    try:
        tcn_model, tcn_metrics, _, _, _ = train_tcn()
        print("✅ TCN Training completed successfully!")
    except Exception as e:
        print(f"❌ Error training TCN: {e}")
        import traceback
        traceback.print_exc()
        return None, None
    
    # Step 2: Train DQN
    print("\n[2/2] Training DQN Agent...")
    try:
        dqn_agent, env, dqn_metrics = train_dqn()
        print("✅ DQN Training completed successfully!")
    except Exception as e:
        print(f"❌ Error training DQN: {e}")
        import traceback
        traceback.print_exc()
        return tcn_model, None
    
    print("\n" + "=" * 60)
    print("✅ FULL SYSTEM TRAINING COMPLETE!")
    print("=" * 60)
    
    return tcn_model, dqn_agent


def predict_live_data(file_path=None, data=None):
    """
    Predict for live data using trained models
    """
    # Step 1: TCN Prediction
    print("\n[1/2] Running TCN Prediction...")
    
    if file_path:
        file_path = str(file_path)
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
            input_data = df.to_dict('records')
        elif file_path.endswith('.json'):
            with open(file_path, 'r') as f:
                input_data = json.load(f)
            if isinstance(input_data, dict):
                input_data = [input_data]
        else:
            raise ValueError("File must be CSV or JSON")
    elif data:
        input_data = data if isinstance(data, list) else [data]
    else:
        if SAMPLE_LIVE_DATA_PATH.exists():
            with open(SAMPLE_LIVE_DATA_PATH, 'r') as f:
                input_data = [json.load(f)]
        else:
            print("Creating sample data...")
            input_data = [{
                "Farmer_ID": "Farmer_9999",
                "Date": "2025-07-15",
                "State": "Indiana",
                "District": "District_D",
                "Crop_Type": "Rice",
                "Land_Area_Hectare": 4.49,
                "Soil_Moisture": 42.5,
                "Rainfall_mm": 8.2,
                "Temperature_C": 28.5,
                "Humidity": 65.0,
                "NDVI_Index": 0.31,
                "Previous_Yield": 1.8,
                "Pest_Attack_Score": 10.5,
                "Water_Stress_Index": 42.0,
                "Insurance_Coverage": 0.7,
                "Historical_Claim_Count": 0,
                "Risk_Score": 50.0,
                "Expected_Yield": 1.6
            }]
    
    if not TCN_MODEL_PATH.exists():
        print(f"❌ TCN model not found at {TCN_MODEL_PATH}")
        print("Please train the model first: python main.py --train")
        return None
    
    try:
        tcn_predictor = TCNPredictor()
        tcn_predictor.load_model()
        
        tcn_results = []
        for record in input_data:
            result = tcn_predictor.predict_with_details(record)
            tcn_results.append(result)
        
        print(f"✅ TCN Prediction complete for {len(tcn_results)} records")
    except Exception as e:
        print(f"❌ Error during TCN prediction: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Step 2: DQN Decision
    print("\n[2/2] Running DQN Decision...")
    
    try:
        dqn_inference = DQNInference()
        dqn_inference.load_agent()
        
        final_decisions = []
        for i, tcn_result in enumerate(tcn_results):
            features = input_data[i] if i < len(input_data) else {}
            decision = dqn_inference.make_decision_from_tcn(tcn_result, features)
            final_decisions.append(decision)
        
        print(f"✅ DQN Decision complete for {len(final_decisions)} records")
    except Exception as e:
        print(f"⚠️ Error during DQN decision: {e}")
        print("Using TCN prediction as final decision...")
        final_decisions = tcn_results
    
    try:
        with open(FINAL_DECISION_PATH, 'w') as f:
            json.dump(final_decisions, f, indent=2)
        print(f"✅ Final decisions saved to {FINAL_DECISION_PATH}")
    except Exception as e:
        print(f"Error saving results: {e}")
    
    return final_decisions


def print_prediction_result(result):
    """Print prediction result in a formatted way"""
    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)
    
    print(f"Farmer ID      : {result.get('farmer_id', 'N/A')}")
    print(f"Date           : {result.get('date', 'N/A')}")
    print("-" * 40)
    print(f"TCN Probability : {result.get('tcn_claim_probability', 0):.4f}")
    print(f"TCN Prediction  : {result.get('tcn_prediction', 'N/A')}")
    print("-" * 40)
    
    if 'decision' in result:
        print(f"DQN Decision   : {result.get('decision', 'Unknown')}")
        print(f"Confidence     : {result.get('confidence', 0):.2%}")
        print(f"Q-Value        : {result.get('q_value', 0):.4f}")
    else:
        print(f"Final Decision : {result.get('tcn_prediction', 'N/A')}")
    
    print("=" * 60)
    
    decision = result.get('decision', result.get('tcn_prediction', 'Unknown'))
    if decision == 'Claim':
        print("💡 RECOMMENDATION: File Insurance Claim")
    elif decision == 'No Claim':
        print("💡 RECOMMENDATION: No Claim Needed")
    else:
        print("💡 RECOMMENDATION: Further Review Required")
    print("=" * 60)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Crop Insurance Prediction System')
    parser.add_argument('--setup', action='store_true', help='Setup project')
    parser.add_argument('--train', action='store_true', help='Train the models')
    parser.add_argument('--predict', action='store_true', help='Run prediction')
    parser.add_argument('--file', type=str, help='Path to data file (CSV or JSON)')
    parser.add_argument('--check', action='store_true', help='Check requirements')
    
    args = parser.parse_args()
    
    if args.check:
        check_requirements()
        return
    
    if args.setup:
        setup()
        return
    
    if args.train:
        train_full_system()
        return
    
    if args.predict:
        results = predict_live_data(file_path=args.file)
        if results:
            if len(results) == 1:
                print_prediction_result(results[0])
            else:
                print(f"\nProcessed {len(results)} records")
                for i, result in enumerate(results):
                    print(f"\n--- Record {i+1} ---")
                    print_prediction_result(result)
        return
    
    # Default: Show help
    print(__doc__)


if __name__ == "__main__":
    main()
