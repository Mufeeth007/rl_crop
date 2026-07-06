"""
Temporal Convolutional Network (TCN) Model for Crop Insurance Prediction
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class Chomp1d(nn.Module):
    """Removes padding from the output of Conv1d"""
    def __init__(self, chomp_size):
        super(Chomp1d, self).__init__()
        self.chomp_size = chomp_size
    
    def forward(self, x):
        if self.chomp_size > 0:
            return x[:, :, :-self.chomp_size]
        return x


class TemporalBlock(nn.Module):
    """Single temporal block with dilated convolution"""
    def __init__(self, n_inputs, n_outputs, kernel_size, stride, dilation, padding, dropout=0.2):
        super(TemporalBlock, self).__init__()
        
        self.conv1 = nn.Conv1d(
            n_inputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(
            n_outputs, n_outputs, kernel_size,
            stride=stride, padding=padding, dilation=dilation
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.net = nn.Sequential(
            self.conv1, self.chomp1, self.relu1, self.dropout1,
            self.conv2, self.chomp2, self.relu2, self.dropout2
        )
        
        self.downsample = nn.Conv1d(n_inputs, n_outputs, 1) if n_inputs != n_outputs else None
        self.relu = nn.ReLU()
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class TemporalConvNet(nn.Module):
    """Temporal Convolutional Network"""
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.2):
        super(TemporalConvNet, self).__init__()
        
        layers = []
        num_levels = len(num_channels)
        
        for i in range(num_levels):
            dilation_size = 2 ** i
            in_channels = num_inputs if i == 0 else num_channels[i-1]
            out_channels = num_channels[i]
            
            layers += [
                TemporalBlock(
                    in_channels, out_channels, kernel_size,
                    stride=1, dilation=dilation_size,
                    padding=(kernel_size - 1) * dilation_size,
                    dropout=dropout
                )
            ]
        
        self.network = nn.Sequential(*layers)
        self.num_channels = num_channels
    
    def forward(self, x):
        return self.network(x)


class TCNClassifier(nn.Module):
    """TCN Classifier for Crop Insurance Prediction"""
    def __init__(self, input_dim, num_channels, kernel_size=3, dropout=0.2, sequence_length=10):
        super(TCNClassifier, self).__init__()
        
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.num_channels = num_channels
        
        self.bn_input = nn.BatchNorm1d(input_dim)
        
        self.tcn = TemporalConvNet(
            num_inputs=input_dim,
            num_channels=num_channels,
            kernel_size=kernel_size,
            dropout=dropout
        )
        
        self.fc1 = nn.Linear(num_channels[-1], 64)
        self.fc2 = nn.Linear(64, 1)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
        self.init_weights()
    
    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.bn_input(x)
        x = self.tcn(x)
        x = x.mean(dim=2)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return torch.sigmoid(x)
    
    def predict(self, x):
        with torch.no_grad():
            prob = self.forward(x)
            pred = (prob >= 0.5).float()
        return pred, prob


class TCNModel:
    """Wrapper class for TCN Model"""
    def __init__(self, input_dim, sequence_length=10, device='cuda'):
        self.input_dim = input_dim
        self.sequence_length = sequence_length
        self.device = device if torch.cuda.is_available() else 'cpu'
        
        self.num_channels = [64, 64, 64, 64]
        self.kernel_size = 3
        self.dropout = 0.2
        
        self.model = TCNClassifier(
            input_dim=input_dim,
            num_channels=self.num_channels,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
            sequence_length=sequence_length
        ).to(self.device)
        
        self.criterion = nn.BCELoss()
        self.optimizer = None
        self.scheduler = None
    
    def set_optimizer(self, learning_rate=0.001):
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5
        )
    
    def forward(self, x):
        return self.model(x)
    
    def predict(self, x):
        return self.model.predict(x)
    
    def train_step(self, x, y):
        self.model.train()
        self.optimizer.zero_grad()
        
        x = x.to(self.device)
        y = y.to(self.device).unsqueeze(1)
        
        output = self.forward(x)
        loss = self.criterion(output, y)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        return loss.item()
    
    def evaluate_step(self, x, y):
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            y = y.to(self.device).unsqueeze(1)
            
            output = self.forward(x)
            loss = self.criterion(output, y)
            
            pred = (output >= 0.5).float()
            correct = (pred == y).sum().item()
        
        return loss.item(), correct, output.cpu().numpy(), pred.cpu().numpy(), y.cpu().numpy()
    
    def save(self, path):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'input_dim': self.input_dim,
            'sequence_length': self.sequence_length,
            'num_channels': self.num_channels,
            'kernel_size': self.kernel_size,
            'dropout': self.dropout,
        }, path)
        print(f"TCN model saved to {path}")
    
    def load(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        print(f"TCN model loaded from {path}")
        return checkpoint