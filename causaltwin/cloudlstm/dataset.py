"""PyTorch Dataset wrapper for CloudLSTM multivariate forecasting windows."""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class CloudLSTMDataset(Dataset):
    """Stores normalized context/target windows and observation masks."""

    def __init__(
        self,
        x: np.ndarray,
        y: np.ndarray,
        x_mask: np.ndarray,
        y_mask: np.ndarray,
    ) -> None:
        self.x = torch.as_tensor(x, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.float32)
        self.x_mask = torch.as_tensor(x_mask, dtype=torch.float32)
        self.y_mask = torch.as_tensor(y_mask, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx], self.x_mask[idx], self.y_mask[idx]
