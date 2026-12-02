# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Support-fitted numerical preprocessing adapted from NVIDIA structured-data-models."""

from __future__ import annotations

import numpy as np
import torch


def moments(x):
    finite = torch.isfinite(x)
    count = finite.sum(0, keepdim=True).clamp_min(1)
    x = x.masked_fill(~finite, torch.nan)
    mean = x.nansum(0, keepdim=True) / count
    var = (x - mean).square().nansum(0, keepdim=True) / count
    return mean, var, count


class NumericView:
    """Standardize and clip numerical columns using support statistics."""

    def __init__(self, outlier_threshold):
        self.outlier_threshold = outlier_threshold

    @staticmethod
    def _tensor(X):
        return torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float64, device="cpu")

    @torch.no_grad()
    def fit(self, X):
        x = self._tensor(X)
        keep = torch.ones(x.shape[1], dtype=torch.bool, device=x.device)
        if len(x) > 1:
            keep = (x != x[:1]).any(0) & ~x.isnan().all(0)
        self.keep_ = keep.cpu().numpy()
        x = x[:, keep]
        self.mean_, var, _ = moments(x)
        self.scale_ = var.sqrt() + 1e-6
        z = ((x - self.mean_) / self.scale_).clamp(-100, 100)
        # ClipSigma uses two passes and sample (rather than population) std.
        mean, var, count = moments(z)
        std = (var * count / (count - 1).clamp_min(1)).sqrt().clamp_min(1e-6)
        keep = torch.isfinite(z) & (
            (z - mean).abs() <= self.outlier_threshold * std
        )
        kept_count = keep.sum(0, keepdim=True)
        kept_mean = z.masked_fill(~keep, 0).sum(
            0, keepdim=True
        ) / kept_count.clamp_min(1)
        kept_var = (
            (z - kept_mean)
            .masked_fill(~keep, 0)
            .square()
            .sum(0, keepdim=True)
        )
        kept_std = (kept_var / (kept_count - 1).clamp_min(1)).sqrt().clamp_min(1e-6)
        mean = torch.where(kept_count > 0, kept_mean, mean)
        std = torch.where(kept_count > 0, kept_std, std)
        self.lower_ = mean - self.outlier_threshold * std
        self.upper_ = mean + self.outlier_threshold * std
        self.X_transformed_ = self._clip(z).numpy()
        return self

    def _clip(self, z):
        delta = z.abs().log1p()
        return torch.minimum(torch.maximum(z, self.lower_ - delta), self.upper_ + delta)

    @torch.no_grad()
    def transform(self, X):
        x = self._tensor(X)[:, self.keep_]
        z = ((x - self.mean_) / self.scale_).clamp(-100, 100)
        return self._clip(z).numpy()
