import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

class ClassifierModelInstance(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.bn1 = nn.BatchNorm1d(256)
        self.fc2 = nn.Linear(256, 128)
        self.bn2 = nn.BatchNorm1d(128)
        self.fc3 = nn.Linear(128, 64)
        self.bn3 = nn.BatchNorm1d(64)
        self.fc4 = nn.Linear(64, 1)  

        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()


    def forward(self, x):
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.dropout(x)
        x = self.fc4(x)  
        return x
    

class ClassifierModel():
    def __init__(self, input_dim, weights_path):
        self.input_dim = input_dim
        self.weights_path = weights_path
        self.model = ClassifierModelInstance(input_dim=input_dim)
        self.model.load_state_dict(torch.load(weights_path))
        logging.info(f"Classifier Model loaded with weights {weights_path}")

    def get_model(self):
        return self.model