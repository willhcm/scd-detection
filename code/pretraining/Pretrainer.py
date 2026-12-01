# pretrainer class for pretraining the model on unlabeled DEM data
# Approach based on Contrastive Predictive Coding.

import sys
from pathlib import Path

CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))

from modelling.MaskRCNN import MaskRCNN
import torch
import torch.nn as nn

class CPCModel(nn.Module):
    def __init__(self, context_size):
        super(CPCModel, self).__init__()
        self.encoder = MaskRCNN().model.backbone
        self.context_size = context_size
        self.context_network = ...
        
        self.predictor = nn.Linear(self.encoder.output_dim, self.encoder.output_dim)
        ...

    def forward(self, x):
        ...

class Pretrainer:
    def __init__(self, model, optimizer, criterion, device):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device

    def pretrain(self, dataloader, epochs):
        self.model.train()
        for epoch in range(epochs):
            running_loss = 0.0
            for i, data in enumerate(dataloader):
                inputs = data['dem'].to(self.device)
                labels = data['label'].to(self.device)

                self.optimizer.zero_grad()

                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()

                running_loss += loss.item()
                if i % 10 == 9:  # print every 10 mini-batches
                    print(f"[{epoch + 1}, {i + 1}] loss: {running_loss / 10:.3f}")
                    running_loss = 0.0

        print("Finished pretraining")