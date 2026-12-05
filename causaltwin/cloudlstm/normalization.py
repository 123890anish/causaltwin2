"""Training-only masked normalization (Standard, Robust, Log1p+Standard) and RevIN for CloudLSTM."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


class TrainOnlyStandardScaler:
    """Fits mean, std, and IQR strictly on training observations where mask == 1."""

    mode: str = "standard"

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self.fitted_on_train_only_: bool = False

    def fit(self, x_train: np.ndarray, mask: np.ndarray | None = None) -> "TrainOnlyStandardScaler":
        arr = np.asarray(x_train, dtype=np.float64)
        m = np.isfinite(arr) if mask is None else ((np.asarray(mask) > 0.5) & np.isfinite(arr))

        flat_x = arr.reshape(-1, arr.shape[-1])
        flat_m = m.reshape(-1, arr.shape[-1])
        n_feat = flat_x.shape[-1]

        means = np.zeros(n_feat, dtype=np.float64)
        stds = np.ones(n_feat, dtype=np.float64)
        iqrs = np.ones(n_feat, dtype=np.float64)

        for idx in range(n_feat):
            valid = flat_x[flat_m[:, idx], idx]
            if valid.size == 0:
                raise ValueError(f"Feature index {idx} has zero valid training observations.")
            means[idx] = float(np.mean(valid))
            std_val = float(np.std(valid))
            stds[idx] = std_val if std_val > 1e-6 else 1.0
            q75, q25 = np.percentile(valid, [75, 25])
            iqr_val = float(q75 - q25)
            iqrs[idx] = iqr_val if iqr_val > 1e-6 else stds[idx]

        self.mean_ = means
        self.std_ = stds
        self.iqr_ = iqrs
        self.fitted_on_train_only_ = True
        return self

    def transform(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TrainOnlyStandardScaler must be fitted before transform().")
        arr = np.asarray(x, dtype=np.float32)
        out = (arr - self.mean_.astype(np.float32)) / self.std_.astype(np.float32)
        if mask is not None:
            out = np.where(np.asarray(mask) > 0.5, out, 0.0).astype(np.float32)
        return out

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("TrainOnlyStandardScaler must be fitted before inverse_transform().")
        arr = np.asarray(x_scaled, dtype=np.float32)
        return arr * self.std_.astype(np.float32) + self.mean_.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "std": self.std_.tolist() if self.std_ is not None else None,
            "iqr": self.iqr_.tolist() if self.iqr_ is not None else None,
            "fitted_on_train_only": self.fitted_on_train_only_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrainOnlyStandardScaler":
        scaler = cls()
        scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        scaler.std_ = np.asarray(payload["std"], dtype=np.float64)
        scaler.iqr_ = np.asarray(payload["iqr"], dtype=np.float64)
        scaler.fitted_on_train_only_ = bool(payload.get("fitted_on_train_only", False))
        return scaler


class TrainOnlyRobustScaler:
    """Experiment A: Training-only median and IQR normalization: (x - median) / iqr."""

    mode: str = "robust"

    def __init__(self) -> None:
        self.median_: np.ndarray | None = None
        self.iqr_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.fitted_on_train_only_: bool = False

    def fit(self, x_train: np.ndarray, mask: np.ndarray | None = None) -> "TrainOnlyRobustScaler":
        arr = np.asarray(x_train, dtype=np.float64)
        m = np.isfinite(arr) if mask is None else ((np.asarray(mask) > 0.5) & np.isfinite(arr))

        flat_x = arr.reshape(-1, arr.shape[-1])
        flat_m = m.reshape(-1, arr.shape[-1])
        n_feat = flat_x.shape[-1]

        medians = np.zeros(n_feat, dtype=np.float64)
        iqrs = np.ones(n_feat, dtype=np.float64)
        stds = np.ones(n_feat, dtype=np.float64)

        for idx in range(n_feat):
            valid = flat_x[flat_m[:, idx], idx]
            if valid.size == 0:
                raise ValueError(f"Feature index {idx} has zero valid training observations.")
            med = float(np.median(valid))
            q75, q25 = np.percentile(valid, [75, 25])
            iqr_val = float(q75 - q25)
            std_val = float(np.std(valid))
            if not (np.isfinite(med) and np.isfinite(iqr_val) and np.isfinite(std_val)):
                raise ValueError(f"Invalid non-finite statistics computed for feature index {idx}.")
            medians[idx] = med
            stds[idx] = std_val if std_val > 1e-6 else 1.0
            iqrs[idx] = iqr_val if iqr_val > 1e-6 else 1.0

        self.median_ = medians
        self.iqr_ = iqrs
        self.std_ = stds
        self.fitted_on_train_only_ = True
        return self

    def transform(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("TrainOnlyRobustScaler must be fitted before transform().")
        arr = np.asarray(x, dtype=np.float32)
        out = (arr - self.median_.astype(np.float32)) / self.iqr_.astype(np.float32)
        if mask is not None:
            out = np.where(np.asarray(mask) > 0.5, out, 0.0).astype(np.float32)
        return out

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        if self.median_ is None or self.iqr_ is None:
            raise RuntimeError("TrainOnlyRobustScaler must be fitted before inverse_transform().")
        arr = np.asarray(x_scaled, dtype=np.float32)
        return arr * self.iqr_.astype(np.float32) + self.median_.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "median": self.median_.tolist() if self.median_ is not None else None,
            "iqr": self.iqr_.tolist() if self.iqr_ is not None else None,
            "std": self.std_.tolist() if self.std_ is not None else None,
            "fitted_on_train_only": self.fitted_on_train_only_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrainOnlyRobustScaler":
        scaler = cls()
        scaler.median_ = np.asarray(payload["median"], dtype=np.float64)
        scaler.iqr_ = np.asarray(payload["iqr"], dtype=np.float64)
        scaler.std_ = np.asarray(payload["std"], dtype=np.float64)
        scaler.fitted_on_train_only_ = bool(payload.get("fitted_on_train_only", False))
        return scaler


class Log1pStandardScaler:
    """Experiment B: log1p(x) on explicitly selected nonnegative features + training-only standardization."""

    mode: str = "log1p_standard"

    def __init__(
        self,
        *,
        feature_names: Sequence[str],
        log1p_features: Sequence[str] = ("latency_p50", "latency_p90"),
        max_log_bound: float = 20.0,
    ) -> None:
        self.feature_names = tuple(feature_names)
        self.log1p_features = tuple(log1p_features)
        unknown = [f for f in self.log1p_features if f not in self.feature_names]
        if unknown:
            raise ValueError(f"Unknown log1p_features {unknown} not in feature_names {self.feature_names}.")
        self.log_indices: tuple[int, ...] = tuple(
            i for i, name in enumerate(self.feature_names) if name in self.log1p_features
        )
        self.max_log_bound = float(max_log_bound)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.orig_std_: np.ndarray | None = None
        self.orig_iqr_: np.ndarray | None = None
        self.fitted_on_train_only_: bool = False

    def _apply_log1p(self, arr: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
        work = np.asarray(arr, dtype=np.float64).copy()
        for idx in self.log_indices:
            chan = work[..., idx]
            valid = np.isfinite(chan) if mask is None else ((np.asarray(mask)[..., idx] > 0.5) & np.isfinite(chan))
            if bool(np.any(chan[valid] < 0.0)):
                raise ValueError(
                    f"Negative values rejected for log1p feature '{self.feature_names[idx]}'."
                )
            work[..., idx] = np.where(valid, np.log1p(np.maximum(chan, 0.0)), 0.0)
        return work

    def fit(self, x_train: np.ndarray, mask: np.ndarray | None = None) -> "Log1pStandardScaler":
        raw = np.asarray(x_train, dtype=np.float64)
        m = np.isfinite(raw) if mask is None else ((np.asarray(mask) > 0.5) & np.isfinite(raw))
        transformed = self._apply_log1p(raw, m)

        flat_raw = raw.reshape(-1, raw.shape[-1])
        flat_tr = transformed.reshape(-1, transformed.shape[-1])
        flat_m = m.reshape(-1, raw.shape[-1])
        n_feat = flat_raw.shape[-1]

        means = np.zeros(n_feat, dtype=np.float64)
        stds = np.ones(n_feat, dtype=np.float64)
        orig_stds = np.ones(n_feat, dtype=np.float64)
        orig_iqrs = np.ones(n_feat, dtype=np.float64)

        for idx in range(n_feat):
            valid_tr = flat_tr[flat_m[:, idx], idx]
            valid_raw = flat_raw[flat_m[:, idx], idx]
            if valid_tr.size == 0:
                raise ValueError(f"Feature index {idx} has zero valid training observations.")
            means[idx] = float(np.mean(valid_tr))
            s = float(np.std(valid_tr))
            stds[idx] = s if s > 1e-6 else 1.0

            os = float(np.std(valid_raw))
            orig_stds[idx] = os if os > 1e-6 else 1.0
            q75, q25 = np.percentile(valid_raw, [75, 25])
            oi = float(q75 - q25)
            orig_iqrs[idx] = oi if oi > 1e-6 else orig_stds[idx]

        self.mean_ = means
        self.std_ = stds
        self.orig_std_ = orig_stds
        self.orig_iqr_ = orig_iqrs
        self.fitted_on_train_only_ = True
        return self

    def transform(self, x: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Log1pStandardScaler must be fitted before transform().")
        work = self._apply_log1p(x, mask)
        out = ((work - self.mean_) / self.std_).astype(np.float32)
        if mask is not None:
            out = np.where(np.asarray(mask) > 0.5, out, 0.0).astype(np.float32)
        return out

    def inverse_transform(self, x_scaled: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Log1pStandardScaler must be fitted before inverse_transform().")
        work = np.asarray(x_scaled, dtype=np.float64) * self.std_ + self.mean_
        for idx in self.log_indices:
            chan = work[..., idx]
            if bool(np.any(chan > self.max_log_bound)):
                raise FloatingPointError(
                    f"Log-space prediction exceeds max_log_bound={self.max_log_bound} for '{self.feature_names[idx]}'."
                )
            work[..., idx] = np.expm1(np.clip(chan, -self.max_log_bound, self.max_log_bound))
        return work.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "feature_names": list(self.feature_names),
            "log1p_features": list(self.log1p_features),
            "max_log_bound": self.max_log_bound,
            "mean": self.mean_.tolist() if self.mean_ is not None else None,
            "std": self.std_.tolist() if self.std_ is not None else None,
            "orig_std": self.orig_std_.tolist() if self.orig_std_ is not None else None,
            "orig_iqr": self.orig_iqr_.tolist() if self.orig_iqr_ is not None else None,
            "fitted_on_train_only": self.fitted_on_train_only_,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "Log1pStandardScaler":
        scaler = cls(
            feature_names=payload["feature_names"],
            log1p_features=payload["log1p_features"],
            max_log_bound=float(payload.get("max_log_bound", 20.0)),
        )
        scaler.mean_ = np.asarray(payload["mean"], dtype=np.float64)
        scaler.std_ = np.asarray(payload["std"], dtype=np.float64)
        scaler.orig_std_ = np.asarray(payload["orig_std"], dtype=np.float64)
        scaler.orig_iqr_ = np.asarray(payload["orig_iqr"], dtype=np.float64)
        scaler.fitted_on_train_only_ = bool(payload.get("fitted_on_train_only", False))
        return scaler


class ReversibleInstanceNorm:
    """Experiment C: Causal RevIN computing per-sample, per-feature stats strictly from context."""

    mode: str = "revin"

    def __init__(
        self,
        *,
        eps: float = 1e-5,
        min_std: float | None = None,
        zero_count_std: float = 1.0,
        clip_normalized: float | None = None,
    ) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps must be strictly positive, got {eps}")
        if min_std is not None and min_std <= 0.0:
            raise ValueError(f"min_std must be strictly positive, got {min_std}")
        if zero_count_std <= 0.0:
            raise ValueError(f"zero_count_std must be strictly positive, got {zero_count_std}")
        if clip_normalized is not None and clip_normalized <= 0.0:
            raise ValueError(f"clip_normalized must be strictly positive, got {clip_normalized}")
        self.eps = float(eps)
        self.min_std = float(min_std) if min_std is not None else None
        self.zero_count_std = float(zero_count_std)
        self.clip_normalized = float(clip_normalized) if clip_normalized is not None else None

    @property
    def effective_std_floor(self) -> float:
        return self.min_std if self.min_std is not None else self.eps

    def normalize_context(
        self,
        x_ctx: np.ndarray,
        x_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Normalize (B, T, F) context strictly using each sample's own observed context."""
        arr = np.asarray(x_ctx, dtype=np.float64)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D context (B, T, F), got {tuple(arr.shape)}")
        m = np.isfinite(arr) if x_mask is None else ((np.asarray(x_mask) > 0.5) & np.isfinite(arr))

        counts = np.sum(m, axis=1, keepdims=True)  # (B, 1, F)
        safe_counts = np.maximum(counts, 1.0)
        masked_vals = np.where(m, arr, 0.0)
        ctx_mean = np.sum(masked_vals, axis=1, keepdims=True) / safe_counts
        sq_diff = np.where(m, (arr - ctx_mean) ** 2, 0.0)
        ctx_var = np.sum(sq_diff, axis=1, keepdims=True) / safe_counts
        std_floor = self.effective_std_floor
        ctx_std = np.maximum(np.sqrt(ctx_var), std_floor)
        # Prevent dividing future targets by a tiny floor when context had zero observed steps.
        ctx_std = np.where(counts > 0.0, ctx_std, self.zero_count_std)

        if not (bool(np.all(np.isfinite(ctx_mean))) and bool(np.all(np.isfinite(ctx_std)))):
            raise FloatingPointError("Non-finite RevIN context statistics computed.")

        x_norm = np.where(m, (arr - ctx_mean) / ctx_std, 0.0)
        if self.clip_normalized is not None:
            x_norm = np.clip(x_norm, -self.clip_normalized, self.clip_normalized)
            x_norm = np.where(m, x_norm, 0.0)
        if not bool(np.all(np.isfinite(x_norm))):
            raise FloatingPointError("Non-finite values produced during RevIN context normalization.")
        return x_norm.astype(np.float32), ctx_mean.astype(np.float32), ctx_std.astype(np.float32)

    def normalize_targets(
        self,
        y_fut: np.ndarray,
        ctx_mean: np.ndarray,
        ctx_std: np.ndarray,
        y_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Normalize future targets using ONLY the precomputed context statistics."""
        arr = np.asarray(y_fut, dtype=np.float64)
        mean_arr = np.asarray(ctx_mean, dtype=np.float64)
        std_arr = np.asarray(ctx_std, dtype=np.float64)
        if not (bool(np.all(np.isfinite(mean_arr))) and bool(np.all(np.isfinite(std_arr)))):
            raise FloatingPointError("Non-finite RevIN context statistics passed to normalize_targets().")
        if bool(np.any(std_arr <= 0.0)):
            raise ValueError("RevIN ctx_std must be strictly positive.")

        out = (arr - mean_arr) / std_arr
        if self.clip_normalized is not None:
            out = np.clip(out, -self.clip_normalized, self.clip_normalized)
        if y_mask is not None:
            m = np.asarray(y_mask) > 0.5
            out = np.where(m, out, 0.0)
            if bool(np.any(~np.isfinite(out[m]))):
                raise FloatingPointError("Non-finite observed normalized targets produced by RevIN.")
        elif not bool(np.all(np.isfinite(out))):
            raise FloatingPointError("Non-finite normalized targets produced by RevIN.")
        return out.astype(np.float32)

    def denormalize_horizon(
        self,
        y_norm: np.ndarray,
        ctx_mean: np.ndarray,
        ctx_std: np.ndarray,
    ) -> np.ndarray:
        """Restore (B, H, F) predictions back to original scale using context statistics."""
        arr = np.asarray(y_norm, dtype=np.float64)
        restored = arr * np.asarray(ctx_std, dtype=np.float64) + np.asarray(ctx_mean, dtype=np.float64)
        if not bool(np.all(np.isfinite(restored))):
            raise FloatingPointError("Non-finite predictions produced during RevIN denormalization.")
        return restored.astype(np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "eps": self.eps,
            "min_std": self.min_std,
            "zero_count_std": self.zero_count_std,
            "clip_normalized": self.clip_normalized,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReversibleInstanceNorm":
        return cls(
            eps=float(payload.get("eps", 1e-5)),
            min_std=payload.get("min_std"),
            zero_count_std=float(payload.get("zero_count_std", 1.0)),
            clip_normalized=payload.get("clip_normalized"),
        )


def build_scaler(
    mode: str,
    *,
    feature_names: Sequence[str] = ("cpu", "mem", "latency_p50", "latency_p90"),
    log1p_features: Sequence[str] = ("latency_p50", "latency_p90"),
) -> TrainOnlyStandardScaler | TrainOnlyRobustScaler | Log1pStandardScaler:
    """Factory for configurable training-only CloudLSTM scalers."""
    if mode == "standard":
        return TrainOnlyStandardScaler()
    if mode == "robust":
        return TrainOnlyRobustScaler()
    if mode == "log1p_standard":
        return Log1pStandardScaler(feature_names=feature_names, log1p_features=log1p_features)
    raise ValueError(f"Unsupported normalization mode '{mode}'.")
