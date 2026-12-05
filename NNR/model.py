"""MLP utility scorer for candidate microservice interventions."""

from __future__ import annotations

import torch
import torch.nn as nn

from NNR.schema import FEATURE_SCHEMA_VERSION, FEATURE_NAMES

ARCHITECTURE_VERSION = "utility_mlp_v2"


class FeatureSchemaError(ValueError):
    """Raised when an input vector does not match the declared feature schema."""


class UtilityMLP(nn.Module):
    """Lightweight MLP scoring feasible intervention feature vectors."""

    def __init__(
        self,
        n_in: int = len(FEATURE_NAMES),
        hidden: tuple[int, ...] = (64, 32),
        p: float = 0.1,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(p)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))

    def set_norm(self, X: torch.Tensor) -> None:
        """Fit normalization statistics on training features only."""
        self.mu = X.mean(0)
        self.sd = X.std(0).clamp_min(1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected_n = self.mu.shape[0]
        if x.ndim != 2 or x.shape[1] != expected_n:
            raise FeatureSchemaError(
                f"feature dimension mismatch: expected {expected_n} "
                f"({FEATURE_SCHEMA_VERSION}: {FEATURE_NAMES}), got {tuple(x.shape)}"
            )
        if not bool(torch.isfinite(x).all()):
            raise FeatureSchemaError("non-finite feature vector")
        return self.net((x - self.mu) / self.sd).squeeze(-1)
