"""
Training script for TCN Model
"""

import torch
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns
import json
from tqdm import tqdm
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import (
    TCN_MODEL_PATH, TCN_PREDICTIONS_PATH, METRICS_PATH,
    CONFUSION_MATRIX_PATH, LOSS_CURVE_PATH, RESULTS_DIR,
    TCN_CONFIG, RANDOM_SEED
)
from preprocessing.preprocess import DataPreprocessor, preprocess_historical_data
from tcn.model import TCNModel


def train_tcn():
    """Train the TCN model"""
    print("=" * 60)
    print("TRAINING TCN MODEL FOR CROP INSURANCE PREDICTION")
    print("=" * 60)
    
    # Set random seeds
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    
    # Preprocess data
    try:
        preprocessor, X_train, X_val, X_test, y_train, y_val, y_test, df_processed = preprocess_historical_data()
    except Exception as e:
        print(f"Error during preprocessing: {e}")
        print("Creating sample data for training...")
        preprocessor = DataPreprocessor()
        df = preprocessor.load_data()
        X, y, df_processed = preprocessor.preprocess(df, fit=True, create_sequences=True)
        X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.split_data(X, y)
        preprocessor.save_preprocessors()
    
    # Check if we have data
    if len(X_train) == 0:
        print("Error: No training data available!")
        return None, None, None, None, None
    
    # Get input dimension
    input_dim = X_train.shape[2]
    sequence_length = X_train.shape[1]
    TCN_CONFIG['input_dim'] = input_dim
    TCN_CONFIG['sequence_length'] = sequence_length
    
    print(f"Input dimension: {input_dim}")
    print(f"Sequence length: {sequence_length}")
    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # Convert to PyTorch tensors
    X_train = torch.FloatTensor(X_train)
    y_train = torch.FloatTensor(y_train)
    X_val = torch.FloatTensor(X_val)
    y_val = torch.FloatTensor(y_val)
    X_test = torch.FloatTensor(X_test)
    y_test = torch.FloatTensor(y_test)
    
    # Initialize model
    model = TCNModel(
        input_dim=input_dim,
        sequence_length=sequence_length,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    model.set_optimizer(learning_rate=TCN_CONFIG['learning_rate'])
    
    print(f"Model device: {model.device}")
    print(f"Number of parameters: {sum(p.numel() for p in model.model.parameters())}")
    
    # Training loop
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []
    
    for epoch in tqdm(range(TCN_CONFIG['num_epochs']), desc="Training Epochs"):
        # Shuffle training data
        idx = torch.randperm(len(X_train))
        X_train_shuffled = X_train[idx]
        y_train_shuffled = y_train[idx]
        
        # Train
        epoch_loss = 0
        correct_train = 0
        total_train = 0
        
        for i in range(0, len(X_train), TCN_CONFIG['batch_size']):
            batch_X = X_train_shuffled[i:i+TCN_CONFIG['batch_size']]
            batch_y = y_train_shuffled[i:i+TCN_CONFIG['batch_size']]
            
            loss = model.train_step(batch_X, batch_y)
            epoch_loss += loss
            
            with torch.no_grad():
                _, preds = model.predict(batch_X)
                # Ensure preds is flattened and matches batch_y shape
                preds_flat = preds.squeeze()
                if len(preds_flat.shape) == 0:
                    preds_flat = preds_flat.unsqueeze(0)
                correct_train += (preds_flat == batch_y).sum().item()
                total_train += len(batch_y)
        
        avg_train_loss = epoch_loss / max(len(X_train) / TCN_CONFIG['batch_size'], 1)
        train_acc = correct_train / max(total_train, 1)
        
        # Validation
        val_loss = 0
        correct_val = 0
        total_val = 0
        
        for i in range(0, len(X_val), TCN_CONFIG['batch_size']):
            batch_X = X_val[i:i+TCN_CONFIG['batch_size']]
            batch_y = y_val[i:i+TCN_CONFIG['batch_size']]
            
            loss, correct, _, _, _ = model.evaluate_step(batch_X, batch_y)
            val_loss += loss
            correct_val += correct
            total_val += len(batch_y)
        
        avg_val_loss = val_loss / max(len(X_val) / TCN_CONFIG['batch_size'], 1)
        val_acc = correct_val / max(total_val, 1)
        
        # Update scheduler
        if model.scheduler:
            model.scheduler.step(avg_val_loss)
        
        # Store metrics
        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        # Check for early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            model.save(TCN_MODEL_PATH)
        else:
            patience_counter += 1
        
        if patience_counter >= TCN_CONFIG['patience']:
            print(f"Early stopping at epoch {epoch+1}")
            break
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: Train Loss={avg_train_loss:.4f}, Val Loss={avg_val_loss:.4f}, "
                  f"Train Acc={train_acc:.4f}, Val Acc={val_acc:.4f}")
    
    # Load best model
    if os.path.exists(TCN_MODEL_PATH):
        model.load(TCN_MODEL_PATH)
    else:
        model.save(TCN_MODEL_PATH)
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("EVALUATING TCN MODEL ON TEST SET")
    print("=" * 60)
    
    all_preds = []
    all_probs = []
    all_labels = []
    
    model.model.eval()
    with torch.no_grad():
        for i in range(0, len(X_test), TCN_CONFIG['batch_size']):
            batch_X = X_test[i:i+TCN_CONFIG['batch_size']]
            batch_y = y_test[i:i+TCN_CONFIG['batch_size']]
            
            _, preds = model.predict(batch_X)
            probs = model.forward(batch_X)
            
            # Convert to numpy and flatten
            preds_np = preds.cpu().numpy().flatten()
            probs_np = probs.cpu().numpy().flatten()
            labels_np = batch_y.cpu().numpy().flatten()
            
            all_preds.extend(preds_np)
            all_probs.extend(probs_np)
            all_labels.extend(labels_np)
    
    # Convert to numpy arrays with proper types
    all_preds = np.array(all_preds, dtype=np.int64)
    all_probs = np.array(all_probs, dtype=np.float64)
    all_labels = np.array(all_labels, dtype=np.int64)
    
    # Ensure all arrays have the same length
    min_len = min(len(all_preds), len(all_labels), len(all_probs))
    all_preds = all_preds[:min_len]
    all_labels = all_labels[:min_len]
    all_probs = all_probs[:min_len]
    
    print(f"Evaluation on {len(all_labels)} samples")
    
    # Calculate metrics
    if len(all_labels) > 0:
        accuracy = accuracy_score(all_labels, all_preds)
        precision = precision_score(all_labels, all_preds, zero_division=0)
        recall = recall_score(all_labels, all_preds, zero_division=0)
        f1 = f1_score(all_labels, all_preds, zero_division=0)
        try:
            roc_auc = roc_auc_score(all_labels, all_probs)
        except:
            roc_auc = 0.5
    else:
        accuracy = precision = recall = f1 = roc_auc = 0
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'roc_auc': float(roc_auc),
        'test_samples': int(len(all_labels))
    }
    
    print("\nTest Set Metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    if len(all_labels) > 0:
        print("\nClassification Report:")
        print(classification_report(all_labels, all_preds, target_names=['No Claim', 'Claim']))
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'actual': all_labels,
        'predicted': all_preds,
        'probability': all_probs
    })
    
    tcn_predictions = {
        'model': 'TCN_Classifier',
        'test_predictions': predictions_df.to_dict('records'),
        'metrics': metrics
    }
    
    os.makedirs(os.path.dirname(TCN_PREDICTIONS_PATH), exist_ok=True)
    with open(TCN_PREDICTIONS_PATH, 'w') as f:
        json.dump(tcn_predictions, f, indent=2)
    print(f"\nTCN predictions saved to {TCN_PREDICTIONS_PATH}")
    
    with open(METRICS_PATH, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {METRICS_PATH}")
    
    # Plot confusion matrix
    if len(all_labels) > 0:
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(all_labels, all_preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['No Claim', 'Claim'],
                    yticklabels=['No Claim', 'Claim'])
        plt.title('Confusion Matrix - TCN Model')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        os.makedirs(os.path.dirname(CONFUSION_MATRIX_PATH), exist_ok=True)
        plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
        print(f"Confusion matrix saved to {CONFUSION_MATRIX_PATH}")
        plt.close()
    
    # Plot loss curves
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Accuracy')
    plt.plot(val_accuracies, label='Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    os.makedirs(os.path.dirname(LOSS_CURVE_PATH), exist_ok=True)
    plt.savefig(LOSS_CURVE_PATH, dpi=300)
    print(f"Loss curves saved to {LOSS_CURVE_PATH}")
    plt.close()
    
    # ROC Curve
    if len(all_labels) > 0 and len(np.unique(all_labels)) > 1:
        plt.figure(figsize=(8, 6))
        from sklearn.metrics import roc_curve
        fpr, tpr, _ = roc_curve(all_labels, all_probs)
        plt.plot(fpr, tpr, label=f'ROC AUC = {roc_auc:.3f}')
        plt.plot([0, 1], [0, 1], 'k--', label='Random')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve - TCN Model')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        roc_path = os.path.join(os.path.dirname(CONFUSION_MATRIX_PATH), 'roc_curve.png')
        plt.savefig(roc_path, dpi=300)
        plt.close()
    
    print("\n" + "=" * 60)
    print("TCN TRAINING COMPLETE!")
    print("=" * 60)
    
    return model, metrics, all_preds, all_probs, all_labels


if __name__ == "__main__":
    train_tcn()