"""CausalTwin-CloudLSTM-Attention: Multivariate LSTM with masked temporal attention for Y_hat(0)."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class CloudLSTMConfig:
    input_dim: int
    output_dim: int
    target_features: tuple[str, ...]
    context_length: int = 256
    prediction_horizon: int = 12
    hidden_size: int = 64
    num_layers: int = 2
    attention_dim: int = 64
    dropout: float = 0.2
    bidirectional: bool = False
    predict_residual_from_last: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["target_features"] = list(self.target_features)
        return d

    @classmethod
    def from_dict(cls, payload: dict) -> "CloudLSTMConfig":
        p = dict(payload)
        p["target_features"] = tuple(p["target_features"])
        return cls(**p)


class CloudLSTMWithAttention(nn.Module):
    """Multivariate LSTM encoder + masked temporal attention + multi-horizon decoder for Y_hat(0)."""

    def __init__(self, config: CloudLSTMConfig) -> None:
        super().__init__()
        self.config = config
        enc_dim = config.hidden_size * (2 if config.bidirectional else 1)

        self.feature_proj = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_size),
            nn.LayerNorm(config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.lstm = nn.LSTM(
            input_size=config.hidden_size,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
            batch_first=True,
        )
        self.attn = nn.Sequential(
            nn.Linear(enc_dim, config.attention_dim),
            nn.Tanh(),
            nn.Linear(config.attention_dim, 1),
        )
        self.decoder = nn.Sequential(
            nn.Linear(enc_dim * 2, config.hidden_size),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_size, config.prediction_horizon * config.output_dim),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for name, param in self.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight" in name and param.ndim >= 2:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def forward_with_attention(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input (batch, seq, features), got {tuple(x.shape)}")
        if x.shape[-1] != self.config.input_dim:
            raise ValueError(f"Expected input_dim={self.config.input_dim}, got {x.shape[-1]}")

        proj = self.feature_proj(x)
        enc_out, _ = self.lstm(proj)  # (B, T, enc_dim)

        scores = self.attn(enc_out).squeeze(-1)  # (B, T)
        if x_mask is not None:
            # Mask timesteps where all input features are unobserved
            step_valid = (x_mask.sum(dim=-1) > 0.0)
            scores = scores.masked_fill(~step_valid, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)  # (B, T)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_out).squeeze(1)  # (B, enc_dim)
        last_hidden = enc_out[:, -1, :]  # (B, enc_dim)

        combined = torch.cat([context, last_hidden], dim=-1)
        flat_out = self.decoder(combined)
        preds = flat_out.view(-1, self.config.prediction_horizon, self.config.output_dim)
        if self.config.predict_residual_from_last:
            out_dim = self.config.output_dim
            if x_mask is not None:
                # Pick last observed value per sample and target channel
                t_idx = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
                valid = (x_mask[:, :, :out_dim] > 0.5)
                last_pos = torch.where(valid, t_idx, torch.zeros_like(t_idx)).max(dim=1).values  # (B, out_dim)
                last_obs = torch.gather(x[:, :, :out_dim], 1, last_pos.unsqueeze(1)).squeeze(1)
            else:
                last_obs = x[:, -1, :out_dim]
            preds = last_obs.unsqueeze(1) + preds
        return preds, attn_weights

    def forward(
        self,
        x: torch.Tensor,
        x_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        preds, _ = self.forward_with_attention(x, x_mask=x_mask)
        return preds

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
