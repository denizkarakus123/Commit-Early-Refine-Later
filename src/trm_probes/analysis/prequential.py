import random

import numpy as np
import torch
import torch.nn as nn


FRACTIONS = [0.02, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00]


TASKS = {
    "arc": "data/arc1concept-aug-1000/probe_train_latents.npz",
    "sudoku": "data/sudoku-extreme-1k-aug-1000/probe_train_latents.npz",
}


class LegacyMLP112(nn.Module):
    def __init__(self, input_dim=1024):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, 112),
            nn.ReLU(),
            nn.Linear(112, 1),
        )

    def forward(self, features):
        return self.layers(features).squeeze(-1)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
