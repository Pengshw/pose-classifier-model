import logging
import torch
import numpy as np
from exception import AppException
class PoseInferenceService:
    def __init__(self, model, threshold=0.5, device='cpu'):
        self.model = model
        self.threshold = threshold
        self.device = device
        logging.info(f"Classifier Loaded with threshold {self.threshold} on device {device}")

    def inference(self, input_array):
        self.model.eval()
        self.model.to(self.device)

        # Convert input to tensor if needed

        if isinstance(input_array, np.ndarray):
            input_tensor = torch.from_numpy(input_array).float()
        else:
            input_tensor = input_array.float()
        if input_tensor.shape[0] != self.model.fc1.in_features:
            raise AppException(f"Input feature size {input_tensor.shape[0]} does not match model expected size {self.model.fc1.in_features}")
        if input_tensor.ndim == 1:
            input_tensor = input_tensor.unsqueeze(0)

        input_tensor = input_tensor.to(self.device)

        with torch.no_grad():
            output = self.model(input_tensor)
            prob = torch.sigmoid(output).item()
            pred = int(prob > self.threshold)

        return str(pred), prob

    