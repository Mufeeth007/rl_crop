"""
TCN Prediction Module for Live Data
"""

import torch
import numpy as np
import pandas as pd
import json
import sys
import os
from pathlib import Path

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import TCN_MODEL_PATH, TCN_CONFIG
from preprocessing.preprocess import DataPreprocessor
from tcn.model import TCNModel


class TCNPredictor:
    """TCN Predictor for live data"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.model = None
        self.is_loaded = False
        
    def load_model(self):
        """Load trained TCN model and preprocessors"""
        # Load preprocessors
        self.preprocessor.load_preprocessors()
        
        # Load model
        input_dim = len(self.preprocessor.feature_columns)
        sequence_length = TCN_CONFIG.get('sequence_length', 10)
        
        self.model = TCNModel(
            input_dim=input_dim,
            sequence_length=sequence_length,
            device='cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.model.load(TCN_MODEL_PATH)
        self.model.model.eval()
        self.is_loaded = True
        print("TCN Predictor loaded successfully!")
        return self
    
    def predict(self, data):
        """
        Predict claim status for live data
        
        Args:
            data: dict or list of dicts or DataFrame
        
        Returns:
            dict with predictions
        """
        if not self.is_loaded:
            self.load_model()
        
        # Convert to DataFrame
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        elif isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            raise ValueError("Data must be dict, list of dicts, or DataFrame")
        
        # Extract Farmer_ID and Date if present
        farmer_ids = df['Farmer_ID'].values if 'Farmer_ID' in df.columns else None
        dates = df['Date'].values if 'Date' in df.columns else None
        
        # Preprocess
        df_processed = self.preprocessor.preprocess_live_data(df)
        
        # Prepare features
        feature_cols = self.preprocessor.feature_columns
        features = df_processed[feature_cols].values
        
        # Create sequences (if single sample, duplicate for sequence length)
        sequence_length = self.model.sequence_length
        
        if len(features) < sequence_length:
            # Pad by repeating the last row
            pad_count = sequence_length - len(features)
            last_row = features[-1:]
            padded = np.vstack([last_row] * pad_count + [features])
            features = padded
        
        # Create sliding window sequences
        sequences = []
        for i in range(len(features) - sequence_length + 1):
            sequences.append(features[i:i+sequence_length])
        
        X = torch.FloatTensor(np.array(sequences)).to(self.model.device)
        
        # Predict
        with torch.no_grad():
            preds, probs = self.model.predict(X)
        
        # Get the last prediction (for the most recent record)
        final_prob = probs[-1].item() if len(probs) > 0 else probs.item()
        final_pred = preds[-1].item() if len(preds) > 0 else preds.item()
        
        results = {
            'claim_probability': float(final_prob),
            'tcn_prediction': 'Claim' if final_pred == 1 else 'No Claim',
            'prediction_class': int(final_pred)
        }
        
        # Include Farmer ID if available
        if farmer_ids is not None:
            results['farmer_id'] = str(farmer_ids[-1])
        
        if dates is not None:
            results['date'] = str(dates[-1])
        
        return results
    
    def predict_with_details(self, data):
        """Predict with detailed output"""
        result = self.predict(data)
        
        # Add additional details
        if 'claim_probability' in result:
            prob = result['claim_probability']
            if prob >= 0.8:
                confidence = 'High'
            elif prob >= 0.5:
                confidence = 'Medium'
            else:
                confidence = 'Low'
            result['confidence_level'] = confidence
        
        return result
    
    def predict_batch(self, data_list):
        """Predict for multiple records"""
        results = []
        for data in data_list:
            result = self.predict(data)
            results.append(result)
        return results


def predict_live_data(file_path=None, data=None):
    """
    Predict claim status for live data
    
    Args:
        file_path: Path to CSV or JSON file
        data: dict or list of dicts
    
    Returns:
        Prediction results
    """
    predictor = TCNPredictor()
    predictor.load_model()
    
    if file_path:
        file_path = Path(file_path)
        if file_path.suffix == '.csv':
            df = pd.read_csv(file_path)
            results = predictor.predict_batch(df.to_dict('records'))
        elif file_path.suffix == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)
            if isinstance(data, dict):
                results = predictor.predict(data)
            elif isinstance(data, list):
                results = predictor.predict_batch(data)
            else:
                raise ValueError("JSON must contain dict or list of dicts")
        else:
            raise ValueError("File must be CSV or JSON")
    elif data:
        if isinstance(data, dict):
            results = predictor.predict(data)
        elif isinstance(data, list):
            results = predictor.predict_batch(data)
        else:
            raise ValueError("Data must be dict or list of dicts")
    else:
        raise ValueError("Either file_path or data must be provided")
    
    return results


if __name__ == "__main__":
    # Test with sample data
    from config import SAMPLE_LIVE_DATA_PATH
    
    # Load sample data
    with open(SAMPLE_LIVE_DATA_PATH, 'r') as f:
        sample_data = json.load(f)
    
    # Predict
    predictor = TCNPredictor()
    predictor.load_model()
    
    result = predictor.predict_with_details(sample_data)
    
    print("\n" + "=" * 60)
    print("TCN PREDICTION FOR LIVE DATA")
    print("=" * 60)
    print(f"Farmer ID: {result.get('farmer_id', 'N/A')}")
    print(f"Claim Probability: {result['claim_probability']:.4f}")
    print(f"TCN Prediction: {result['tcn_prediction']}")
    print(f"Confidence Level: {result.get('confidence_level', 'N/A')}")
    print("=" * 60)