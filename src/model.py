"""LSTM next-step forecaster."""
import torch.nn as nn

from .enums import Model


class LSTMForecaster(nn.Module):
    def __init__(self, hidden=Model.HIDDEN, layers=Model.LAYERS):
        super().__init__()
        self.lstm = nn.LSTM(input_size=int(Model.INPUT_SIZE), hidden_size=int(hidden),
                            num_layers=int(layers), batch_first=True)
        self.head = nn.Linear(int(hidden), int(Model.OUTPUT_SIZE))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])
