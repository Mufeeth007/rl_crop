"""
Data Preprocessing Module for Crop Insurance Dataset
Handles cleaning, encoding, scaling, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    ENCODER_PATH, SCALER_PATH, FEATURE_COLUMNS_PATH,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COLUMN,
    TRAIN_SPLIT, VAL_SPLIT, TEST_SPLIT, RANDOM_SEED,
    HISTORICAL_DATA_PATH
)


class DataPreprocessor:
    """Handles all data preprocessing operations"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.encoders = {}
        self.feature_columns = None
        self.is_fitted = False
        
    def load_data(self, file_path=None):
        """Load historical dataset from CSV"""
        if file_path is None:
            file_path = "D:/Agri_ml/data.csv"
        
        file_path = str(file_path)
        
        if not os.path.exists(file_path):
            print(f"Warning: Data file not found at {file_path}")
            # Try to find CSV in data directory
            data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
            if os.path.exists(data_dir):
                csv_files = [f for f in os.listdir(data_dir) if f.endswith('.csv')]
                if csv_files:
                    file_path = os.path.join(data_dir, csv_files[0])
                    print(f"Found alternative file: {file_path}")
                else:
                    print("No CSV files found. Creating sample data...")
                    self._create_sample_data()
                    file_path = str(HISTORICAL_DATA_PATH)
            else:
                print("Data directory not found. Creating sample data...")
                self._create_sample_data()
                file_path = str(HISTORICAL_DATA_PATH)
        
        # Try to read with different delimiters
        try:
            df = pd.read_csv(file_path)
            print(f"Loaded data with shape: {df.shape}")
            
            # Check if data was loaded as single column
            if len(df.columns) == 1 and df.iloc[0, 0] is not None:
                print("Data appears to be in a single column. Attempting to fix...")
                # Try reading with different delimiter
                try:
                    df = pd.read_csv(file_path, delimiter='\t')
                except:
                    df = pd.read_csv(file_path, delimiter=';')
                print(f"Reloaded data with shape: {df.shape}")
            
            # If still only one column, try to parse the data
            if len(df.columns) == 1:
                print("Data is in single column format. Attempting to parse...")
                # Try to read with header=None and parse
                df = pd.read_csv(file_path, header=None)
                # Try to detect if it's comma-separated values in a single column
                if len(df.columns) == 1:
                    # Split the single column by comma or tab
                    first_row = str(df.iloc[0, 0])
                    if ',' in first_row:
                        data_rows = []
                        for idx, row in df.iterrows():
                            data_rows.append(str(row[0]).split(','))
                        df = pd.DataFrame(data_rows)
                    elif '\t' in first_row:
                        data_rows = []
                        for idx, row in df.iterrows():
                            data_rows.append(str(row[0]).split('\t'))
                        df = pd.DataFrame(data_rows)
                    print(f"Parsed data with shape: {df.shape}")
            
        except Exception as e:
            print(f"Error loading data: {e}")
            print("Creating sample data...")
            self._create_sample_data()
            df = pd.read_csv(file_path)
        
        # Clean column names
        df.columns = df.columns.str.strip()
        
        # Ensure numeric columns are properly typed
        for col in df.columns:
            try:
                if col not in CATEGORICAL_FEATURES and col != 'Farmer_ID' and col != 'Date':
                    df[col] = pd.to_numeric(df[col], errors='ignore')
            except:
                pass
        
        print(f"Final data shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        return df
    
    def _create_sample_data(self):
        """Create sample data for demonstration"""
        print("Generating sample crop insurance data...")
        
        np.random.seed(RANDOM_SEED)
        n_samples = 2000
        
        # Generate synthetic data with realistic ranges
        states = ['Indiana', 'California', 'Illinois', 'Ohio', 'Texas', 'Nebraska', 'Minnesota', 'Iowa']
        districts = ['District_A', 'District_B', 'District_C', 'District_D', 'District_E']
        crops = ['Rice', 'Wheat', 'Corn', 'Cotton', 'Soybean']
        
        data = {
            'Farmer_ID': [f'Farmer_{i:04d}' for i in range(n_samples)],
            'Date': pd.date_range('2020-01-01', periods=n_samples).tolist(),
            'State': np.random.choice(states, n_samples),
            'District': np.random.choice(districts, n_samples),
            'Crop_Type': np.random.choice(crops, n_samples),
            'Land_Area_Hectare': np.random.uniform(1, 20, n_samples),
            'Soil_Moisture': np.random.uniform(20, 80, n_samples),
            'Rainfall_mm': np.random.uniform(0, 300, n_samples),
            'Temperature_C': np.random.uniform(10, 40, n_samples),
            'Humidity': np.random.uniform(30, 100, n_samples),
            'NDVI_Index': np.random.uniform(0.1, 0.9, n_samples),
            'Previous_Yield': np.random.uniform(0.5, 6, n_samples),
            'Pest_Attack_Score': np.random.uniform(0, 20, n_samples),
            'Water_Stress_Index': np.random.uniform(0, 80, n_samples),
            'Insurance_Coverage': np.random.uniform(0, 1, n_samples),
            'Historical_Claim_Count': np.random.randint(0, 5, n_samples),
            'Risk_Score': np.random.uniform(10, 90, n_samples),
            'Expected_Yield': np.random.uniform(0.5, 6, n_samples),
        }
        
        df = pd.DataFrame(data)
        
        # Generate target based on features
        risk_factors = (
            df['Risk_Score'] / 100 * 0.4 +
            df['Water_Stress_Index'] / 100 * 0.2 +
            (df['Pest_Attack_Score'] / 20) * 0.2 +
            (1 - df['NDVI_Index']) * 0.1 +
            (df['Historical_Claim_Count'] / 5) * 0.1
        )
        
        noise = np.random.uniform(0, 0.3, n_samples)
        claim_prob = risk_factors + noise
        df['Claim_Status'] = (claim_prob > 0.5).astype(int)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(HISTORICAL_DATA_PATH), exist_ok=True)
        
        # Save to file
        df.to_csv(HISTORICAL_DATA_PATH, index=False)
        print(f"Sample data created at {HISTORICAL_DATA_PATH}")
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            print(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
            
            for col in NUMERICAL_FEATURES:
                if col in df.columns and df[col].isnull().any():
                    median_val = df[col].median()
                    df[col] = df[col].fillna(median_val)
                    print(f"Filled missing values in {col} with median: {median_val}")
            
            for col in CATEGORICAL_FEATURES:
                if col in df.columns and df[col].isnull().any():
                    mode_val = df[col].mode()[0]
                    df[col] = df[col].fillna(mode_val)
                    print(f"Filled missing values in {col} with mode: {mode_val}")
        
        return df
    
    def encode_categorical(self, df, fit=True):
        """Encode categorical features using LabelEncoder"""
        df_encoded = df.copy()
        
        for col in CATEGORICAL_FEATURES:
            if col in df_encoded.columns:
                if fit:
                    encoder = LabelEncoder()
                    # Handle NaN values
                    df_encoded[col] = df_encoded[col].fillna('Unknown')
                    df_encoded[col] = encoder.fit_transform(df_encoded[col].astype(str))
                    self.encoders[col] = encoder
                else:
                    encoder = self.encoders.get(col)
                    if encoder:
                        df_encoded[col] = df_encoded[col].astype(str)
                        # Handle unseen labels
                        unseen_mask = ~df_encoded[col].isin(encoder.classes_)
                        if unseen_mask.any():
                            # Map unseen to first class
                            df_encoded.loc[unseen_mask, col] = encoder.classes_[0]
                        df_encoded[col] = encoder.transform(df_encoded[col])
                    else:
                        print(f"Warning: No encoder found for {col}")
        
        return df_encoded
    
    def scale_features(self, df, fit=True):
        """Scale numerical features using StandardScaler"""
        df_scaled = df.copy()
        available_features = [col for col in NUMERICAL_FEATURES if col in df_scaled.columns]
        
        if len(available_features) == 0:
            print("Warning: No numerical features found for scaling!")
            return df_scaled
        
        if fit:
            self.scaler.fit(df_scaled[available_features])
            self.is_fitted = True
        
        df_scaled[available_features] = self.scaler.transform(df_scaled[available_features])
        
        return df_scaled
    
    def create_sequences(self, df, sequence_length=10):
        """Create sequences for TCN training"""
        sequences = []
        targets = []
        
        # Get feature columns (exclude ID, Date, Target)
        feature_cols = [col for col in df.columns if col not in ['Farmer_ID', 'Date', TARGET_COLUMN]]
        
        if 'Farmer_ID' in df.columns:
            farmer_ids = df['Farmer_ID'].unique()
            for farmer_id in farmer_ids:
                farmer_data = df[df['Farmer_ID'] == farmer_id].sort_values('Date')
                if len(farmer_data) >= sequence_length:
                    features = farmer_data[feature_cols].values
                    target = farmer_data[TARGET_COLUMN].values
                    
                    for i in range(len(farmer_data) - sequence_length + 1):
                        sequences.append(features[i:i+sequence_length])
                        targets.append(target[i+sequence_length-1])
        else:
            features = df[feature_cols].values
            target = df[TARGET_COLUMN].values
            
            for i in range(len(df) - sequence_length + 1):
                sequences.append(features[i:i+sequence_length])
                targets.append(target[i+sequence_length-1])
        
        if len(sequences) == 0:
            print(f"Warning: No sequences created. Need at least {sequence_length} samples per farmer.")
            # Use sliding window on entire dataset
            features = df[feature_cols].values
            target = df[TARGET_COLUMN].values
            
            for i in range(len(df) - sequence_length + 1):
                sequences.append(features[i:i+sequence_length])
                targets.append(target[i+sequence_length-1])
        
        return np.array(sequences, dtype=np.float32), np.array(targets, dtype=np.float32)
    
    def preprocess(self, df, fit=True, create_sequences=True):
        """Complete preprocessing pipeline"""
        df = self.handle_missing_values(df)
        
        if fit:
            self.feature_columns = [col for col in df.columns if col not in ['Farmer_ID', 'Date', TARGET_COLUMN]]
        
        df = self.encode_categorical(df, fit=fit)
        df = self.scale_features(df, fit=fit)
        
        if create_sequences:
            sequences, targets = self.create_sequences(df)
            return sequences, targets, df
        
        return df
    
    def split_data(self, X, y):
        """Split data into train, validation, test sets"""
        if len(X) < 2:
            print("Warning: Not enough samples for splitting. Using 70/30 split.")
            split_idx = int(len(X) * 0.7)
            X_train = X[:split_idx]
            y_train = y[:split_idx]
            X_val = X[split_idx:int(split_idx + len(X)*0.15)]
            y_val = y[split_idx:int(split_idx + len(X)*0.15)]
            X_test = X[int(split_idx + len(X)*0.15):]
            y_test = y[int(split_idx + len(X)*0.15):]
            return X_train, X_val, X_test, y_train, y_val, y_test
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=(VAL_SPLIT + TEST_SPLIT), 
            random_state=RANDOM_SEED, stratify=y if len(np.unique(y)) > 1 else None
        )
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=(TEST_SPLIT / (VAL_SPLIT + TEST_SPLIT)),
            random_state=RANDOM_SEED, stratify=y_temp if len(np.unique(y_temp)) > 1 else None
        )
        
        print(f"Train size: {len(X_train)}, Validation size: {len(X_val)}, Test size: {len(X_test)}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_preprocessors(self):
        """Save encoders and scaler"""
        os.makedirs(os.path.dirname(ENCODER_PATH), exist_ok=True)
        joblib.dump(self.encoders, ENCODER_PATH)
        joblib.dump(self.scaler, SCALER_PATH)
        joblib.dump(self.feature_columns, FEATURE_COLUMNS_PATH)
        print(f"Preprocessors saved to {os.path.dirname(ENCODER_PATH)}")
    
    def load_preprocessors(self):
        """Load encoders and scaler"""
        self.encoders = joblib.load(ENCODER_PATH)
        self.scaler = joblib.load(SCALER_PATH)
        self.feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
        self.is_fitted = True
        print(f"Preprocessors loaded from {os.path.dirname(ENCODER_PATH)}")
    
    def preprocess_live_data(self, df):
        """Preprocess live data for prediction"""
        df = df.copy()
        
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0
        
        df = self.handle_missing_values(df)
        df = self.encode_categorical(df, fit=False)
        df = self.scale_features(df, fit=False)
        
        return df


def preprocess_historical_data():
    """Main function to preprocess historical data"""
    preprocessor = DataPreprocessor()
    
    df = preprocessor.load_data()
    X, y, df_processed = preprocessor.preprocess(df, fit=True, create_sequences=True)
    
    if len(X) == 0:
        print("Error: No sequences created. Check your data.")
        return preprocessor, np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), np.array([]), df_processed
    
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
    preprocessor.save_preprocessors()
    
    print(f"Preprocessing complete! Training samples: {len(X_train)}")
    
    return preprocessor, X_train, X_val, X_test, y_train, y_val, y_test, df_processed


if __name__ == "__main__":
    preprocess_historical_data()