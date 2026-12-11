"""PyTorch surrogate architectures (#4-#9) for v2 (9-channel dual-formation input)."""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

from experiments.surrogate_v1.models_torch import (
    ALL_ML_MODELS,
    AggregateFeatureMLP,
    ModelKind,
    ValueMapEncoderV,
    count_trainable_parameters,
    extract_unit_point_features,
)

PLACEMENT_CHANNELS_V2 = 9


class DownstreamPredictorHV2(nn.Module):
    """Shared h_psi(x, V) used identically across v2 models #6, #7, #8, and #9."""

    def __init__(
        self,
        placement_channels: int = PLACEMENT_CHANNELS_V2,
        k_channels: int = 8,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.placement_channels = placement_channels
        self.k_channels = k_channels
        self.conv = nn.Sequential(
            nn.Conv2d(placement_channels + k_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * 4 + placement_channels * k_channels, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_dim),
        )

    def forward(
        self,
        placement_grid: torch.Tensor,
        value_map: torch.Tensor,
    ) -> torch.Tensor:
        combined = torch.cat([placement_grid, value_map], dim=1)
        conv_feat = self.conv(combined).flatten(1)
        point_feat = extract_unit_point_features(value_map, placement_grid)
        return self.head(torch.cat([conv_feat, point_feat], dim=1))


class DirectSpatialCNNV2(nn.Module):
    """Model #5: Direct spatial predictor g_theta(x, t) parameter-matched to #7 (±10%)."""

    def __init__(
        self,
        placement_channels: int = PLACEMENT_CHANNELS_V2,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3 + placement_channels, 36, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(36, 72, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(72, 72, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.head = nn.Sequential(
            nn.Linear(72 * 4 + placement_channels * 3, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, out_dim),
        )

    def forward(
        self,
        raw_terrain: torch.Tensor,
        placement_grid: torch.Tensor,
        analytical_vmap: torch.Tensor,
        agg_features: torch.Tensor,
    ) -> torch.Tensor:
        del analytical_vmap, agg_features
        combined = torch.cat([placement_grid, raw_terrain], dim=1)
        conv_feat = self.conv(combined).flatten(1)
        point_feat = extract_unit_point_features(raw_terrain, placement_grid)
        return self.head(torch.cat([conv_feat, point_feat], dim=1))


class AnalyticalValueMapSurrogateV2(nn.Module):
    """Model #6 (H1b baseline): Fixed analytical K-channel map -> shared h_psi."""

    def __init__(
        self,
        placement_channels: int = PLACEMENT_CHANNELS_V2,
        k_channels: int = 8,
        out_dim: int = 2,
    ) -> None:
        super().__init__()
        self.predictor = DownstreamPredictorHV2(
            placement_channels=placement_channels,
            k_channels=k_channels,
            out_dim=out_dim,
        )

    def forward(
        self,
        raw_terrain: torch.Tensor,
        placement_grid: torch.Tensor,
        analytical_vmap: torch.Tensor,
        agg_features: torch.Tensor,
    ) -> torch.Tensor:
        del raw_terrain, agg_features
        return self.predictor(placement_grid, analytical_vmap)


class ValueMapSurrogateV2(nn.Module):
    """Models #7 (proposed), #8 (spatial shuffle), and #9 (unconstrained bottleneck)."""

    def __init__(
        self,
        placement_channels: int = PLACEMENT_CHANNELS_V2,
        k_channels: int = 8,
        out_dim: int = 2,
        *,
        constrained: bool = True,
        shuffle_spatial: bool = False,
        grid_hw: tuple[int, int] = (40, 40),
        shuffle_seed: int = 777,
    ) -> None:
        super().__init__()
        self.constrained = constrained
        self.shuffle_spatial = shuffle_spatial
        self.encoder = ValueMapEncoderV(
            in_channels=3, k_channels=k_channels, constrained=constrained
        )
        self.predictor = DownstreamPredictorHV2(
            placement_channels=placement_channels,
            k_channels=k_channels,
            out_dim=out_dim,
        )
        gen = torch.Generator().manual_seed(shuffle_seed)
        perm = torch.randperm(grid_hw[0] * grid_hw[1], generator=gen)
        self.register_buffer("spatial_perm", perm)
        self._last_vmap: torch.Tensor | None = None

    def compute_value_map(self, raw_terrain: torch.Tensor) -> torch.Tensor:
        vmap = self.encoder(raw_terrain)
        if self.shuffle_spatial:
            b, c, h, w = vmap.shape
            flat = vmap.reshape(b, c, h * w)
            perm = self.spatial_perm
            assert isinstance(perm, torch.Tensor)
            vmap = flat[:, :, perm].reshape(b, c, h, w)
        return vmap

    def forward(
        self,
        raw_terrain: torch.Tensor,
        placement_grid: torch.Tensor,
        analytical_vmap: torch.Tensor,
        agg_features: torch.Tensor,
        *,
        override_vmap: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del analytical_vmap, agg_features
        vmap = (
            self.compute_value_map(raw_terrain)
            if override_vmap is None
            else override_vmap
        )
        self._last_vmap = vmap
        return self.predictor(placement_grid, vmap)

    def smoothness_penalty(self) -> torch.Tensor:
        if not self.constrained or self._last_vmap is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        v = self._last_vmap
        dx = torch.abs(v[:, :, 1:, :] - v[:, :, :-1, :]).mean()
        dy = torch.abs(v[:, :, :, 1:] - v[:, :, :, :-1]).mean()
        return dx + dy


def build_model_v2(
    kind: ModelKind,
    *,
    agg_in_dim: int,
    k_channels: int = 8,
    out_dim: int = 2,
    shuffle_seed: int = 777,
) -> nn.Module:
    if kind == "aggregate_mlp":
        return AggregateFeatureMLP(in_dim=agg_in_dim, out_dim=out_dim)
    if kind == "direct_spatial_cnn":
        return DirectSpatialCNNV2(out_dim=out_dim)
    if kind == "analytical_value_map":
        return AnalyticalValueMapSurrogateV2(k_channels=k_channels, out_dim=out_dim)
    if kind == "learned_value_map":
        return ValueMapSurrogateV2(
            k_channels=k_channels,
            out_dim=out_dim,
            constrained=True,
            shuffle_spatial=False,
        )
    if kind == "shuffled_value_map":
        return ValueMapSurrogateV2(
            k_channels=k_channels,
            out_dim=out_dim,
            constrained=True,
            shuffle_spatial=True,
            shuffle_seed=shuffle_seed,
        )
    if kind == "unconstrained_bottleneck":
        return ValueMapSurrogateV2(
            k_channels=k_channels,
            out_dim=out_dim,
            constrained=False,
            shuffle_spatial=False,
        )
    raise ValueError(f"unsupported model kind: {kind!r}")


def verify_parameter_budget_parity_v2(
    k_channels: int = 8, out_dim: int = 2
) -> tuple[int, int, float]:
    """Verify §8.3: trainable parameters of v2 #5 and #7 are within ±10%."""
    p5 = count_trainable_parameters(DirectSpatialCNNV2(out_dim=out_dim))
    p7 = count_trainable_parameters(
        ValueMapSurrogateV2(k_channels=k_channels, out_dim=out_dim)
    )
    rel_diff = abs(p5 - p7) / max(p7, 1)
    if rel_diff > 0.10:
        raise AssertionError(
            f"Parameter budget violation (§8.3): #5={p5}, #7={p7}, diff={rel_diff:.2%}"
        )
    return p5, p7, rel_diff


@dataclass
class DeepEnsembleSurrogateV2:
    """Deep Ensemble of M independent v2 models with target standardization."""

    kind: ModelKind
    models: list[nn.Module]
    y_mean: NDArray[np.float32]
    y_std: NDArray[np.float32]
    agg_mean: NDArray[np.float32]
    agg_std: NDArray[np.float32]
    device: torch.device

    @torch.no_grad()
    def predict(
        self,
        raw_terrain: NDArray[np.float32],
        placement_grid: NDArray[np.float32],
        analytical_vmap: NDArray[np.float32],
        agg_features: NDArray[np.float32],
        *,
        batch_size: int = 256,
        override_vmap: NDArray[np.float32] | None = None,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        n = placement_grid.shape[0]
        norm_agg = (agg_features - self.agg_mean) / self.agg_std
        preds_all = []
        for model in self.models:
            model.eval()
            chunks = []
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                rt = torch.from_numpy(raw_terrain[start:end]).to(self.device)
                pg = torch.from_numpy(placement_grid[start:end]).to(self.device)
                av = torch.from_numpy(analytical_vmap[start:end]).to(self.device)
                af = torch.from_numpy(norm_agg[start:end]).to(self.device)
                if override_vmap is not None and isinstance(model, ValueMapSurrogateV2):
                    ov = torch.from_numpy(override_vmap[start:end]).to(self.device)
                    out = model(rt, pg, av, af, override_vmap=ov)
                else:
                    out = model(rt, pg, av, af)
                chunks.append(out.cpu().numpy())
            pred = np.concatenate(chunks, axis=0)
            preds_all.append(pred * self.y_std + self.y_mean)
        stacked = np.stack(preds_all, axis=0).astype(np.float64)
        return np.mean(stacked, axis=0), np.std(stacked, axis=0)


def train_deep_ensemble_v2(
    kind: ModelKind,
    raw_terrain: NDArray[np.float32],
    placement_grid: NDArray[np.float32],
    analytical_vmap: NDArray[np.float32],
    agg_features: NDArray[np.float32],
    targets: NDArray[np.float32],
    *,
    ensemble_size: int = 5,
    k_channels: int = 8,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    tv_weight: float = 0.01,
    seed: int = 0,
    device: torch.device | None = None,
) -> DeepEnsembleSurrogateV2:
    """Train an M-member Deep Ensemble on GPU/CPU with identical compute budget."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else device
    )
    y_mean = np.mean(targets, axis=0).astype(np.float32)
    y_std = np.maximum(np.std(targets, axis=0), 1e-6).astype(np.float32)
    y_norm = ((targets - y_mean) / y_std).astype(np.float32)

    agg_f64 = agg_features.astype(np.float64)
    agg_mean = np.mean(agg_f64, axis=0).astype(np.float32)
    raw_agg_std = np.std(agg_f64, axis=0)
    agg_std = np.where(raw_agg_std < 1e-6, 1.0, raw_agg_std).astype(np.float32)
    agg_norm = ((agg_features - agg_mean) / agg_std).astype(np.float32)

    n = targets.shape[0]
    t_raw = torch.from_numpy(raw_terrain).to(dev)
    t_pl = torch.from_numpy(placement_grid).to(dev)
    t_ana = torch.from_numpy(analytical_vmap).to(dev)
    t_agg = torch.from_numpy(agg_norm).to(dev)
    t_y = torch.from_numpy(y_norm).to(dev)

    models: list[nn.Module] = []
    for member in range(ensemble_size):
        member_seed = seed * 1009 + member * 37 + 17
        torch.manual_seed(member_seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(member_seed)
        model = build_model_v2(
            kind,
            agg_in_dim=agg_features.shape[1],
            k_channels=k_channels,
            out_dim=targets.shape[1],
            shuffle_seed=777 + member,
        ).to(dev)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        rng = np.random.default_rng(member_seed)
        model.train()
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(n)).to(dev)
            for start in range(0, n, batch_size):
                idx = perm[start : min(start + batch_size, n)]
                optimizer.zero_grad(set_to_none=True)
                pred = model(t_raw[idx], t_pl[idx], t_ana[idx], t_agg[idx])
                loss = F.mse_loss(pred, t_y[idx])
                if isinstance(model, ValueMapSurrogateV2) and model.constrained:
                    loss = loss + tv_weight * model.smoothness_penalty()
                loss.backward()
                optimizer.step()
        model.eval()
        models.append(model)

    return DeepEnsembleSurrogateV2(
        kind=kind,
        models=models,
        y_mean=y_mean,
        y_std=y_std,
        agg_mean=agg_mean,
        agg_std=agg_std,
        device=dev,
    )


def finetune_deep_ensemble_v2(
    pretrained: DeepEnsembleSurrogateV2,
    raw_terrain: NDArray[np.float32],
    placement_grid: NDArray[np.float32],
    analytical_vmap: NDArray[np.float32],
    agg_features: NDArray[np.float32],
    targets: NDArray[np.float32],
    *,
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    tv_weight: float = 1e-3,
    seed: int = 0,
) -> DeepEnsembleSurrogateV2:
    """Finetune a deep-copied pretrained v2 ensemble on online observations."""
    dev = pretrained.device
    y_norm = ((targets - pretrained.y_mean) / pretrained.y_std).astype(np.float32)
    agg_norm = ((agg_features - pretrained.agg_mean) / pretrained.agg_std).astype(
        np.float32
    )
    n = targets.shape[0]
    t_raw = torch.from_numpy(raw_terrain).to(dev)
    t_pl = torch.from_numpy(placement_grid).to(dev)
    t_ana = torch.from_numpy(analytical_vmap).to(dev)
    t_agg = torch.from_numpy(agg_norm).to(dev)
    t_y = torch.from_numpy(y_norm).to(dev)

    models: list[nn.Module] = []
    for member_idx, base_model in enumerate(pretrained.models):
        model = copy.deepcopy(base_model).to(dev)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        rng = np.random.default_rng(seed * 1009 + member_idx * 37 + 19)
        model.train()
        for _ in range(epochs):
            perm = torch.from_numpy(rng.permutation(n)).to(dev)
            for start in range(0, n, batch_size):
                idx = perm[start : min(start + batch_size, n)]
                optimizer.zero_grad(set_to_none=True)
                pred = model(t_raw[idx], t_pl[idx], t_ana[idx], t_agg[idx])
                loss = F.mse_loss(pred, t_y[idx])
                if isinstance(model, ValueMapSurrogateV2) and model.constrained:
                    loss = loss + tv_weight * model.smoothness_penalty()
                loss.backward()
                optimizer.step()
        model.eval()
        models.append(model)

    return DeepEnsembleSurrogateV2(
        kind=pretrained.kind,
        models=models,
        y_mean=pretrained.y_mean.copy(),
        y_std=pretrained.y_std.copy(),
        agg_mean=pretrained.agg_mean.copy(),
        agg_std=pretrained.agg_std.copy(),
        device=dev,
    )


__all__ = [
    "ALL_ML_MODELS",
    "AnalyticalValueMapSurrogateV2",
    "DeepEnsembleSurrogateV2",
    "DirectSpatialCNNV2",
    "DownstreamPredictorHV2",
    "ModelKind",
    "PLACEMENT_CHANNELS_V2",
    "ValueMapSurrogateV2",
    "build_model_v2",
    "count_trainable_parameters",
    "finetune_deep_ensemble_v2",
    "train_deep_ensemble_v2",
    "verify_parameter_budget_parity_v2",
]
