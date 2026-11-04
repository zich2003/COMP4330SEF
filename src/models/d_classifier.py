import torch.nn as nn

"""
args:   
    Core Goal:  ACCURACY = around 50% (0.5)
"""

class DomainClassifier(nn.Module):
    def __init__(self, input_dim, hidden_size=128):
        
        super().__init__()
        
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
            
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(inplace=True),
            
            nn.Dropout(0.3),
            nn.Linear(hidden_size, 1) 
        )
        
        
    def forward(self, x):
        return self.mlp(x)
