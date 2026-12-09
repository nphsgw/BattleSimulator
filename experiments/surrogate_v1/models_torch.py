"""PyTorch surrogate architectures (#4-#9) and Deep Ensemble wrapper (§4.3, §8.1-8.4).

Executed inside the dedicated GPU ML environment (.venv-ml, Python 3.12 + PyTorch CUDA).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numpy.typing import NDArray

ModelKind = Literal[
    "aggregate_mlp",
    "direct_spatial_cnn",
    "analytical_value_map",
    "learned_value_map",
    "shuffled_value_map",
    "unconstrained_bottleneck",
]

ALL_ML_MODELS: tuple[ModelKind, ...] = (
    "aggregate_mlp",
    "direct_spatial_cnn",
    "analytical_value_map",
    "learned_value_map",
    "shuffled_value_map",
    "unconstrained_bottleneck",
)


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def extract_unit_point_features(
    spatial_map: torch.Tensor,
    placement_grid: torch.Tensor,
) -> torch.Tensor:
    """Sample spatial_map (B, C, H, W) at the 4 unit locations encoded in placement_grid (B, 4, H, W).

    Returns shape (B, 4 * C).
    """
    # Normalize each placement channel so weighted sum extracts the exact cell value.
    weights = placement_grid / placement_grid.sum(dim=(2, 3), keepdim=True).clamp(
        min=1.0
    )
    # einsum: (B, 4, H, W) x (B, C, H, W) -> (B, 4, C)
    sampled = torch.einsum("buhw,bchw->buc", weights, spatial_map)
    return sampled.reshape(spatial_map.shape[0], -1)


class DownstreamPredictorH(nn.Module):
    """Shared h_psi(x, V) used identically across models #6, #7, #8, and #9 (§8.1, §8.3)."""

    def __init__(self, k_channels: int = 8, out_dim: int = 2) -> None:
        super().__init__()
        self.k_channels = k_channels
        self.conv = nn.Sequential(
            nn.Conv2d(4 + k_channels, 32, kernel_size=3, padding=1),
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
            nn.Linear(64 * 4 + 4 * k_channels, 64),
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


class ValueMapEncoderV(nn.Module):
    """Placement-independent spatial encoder v_phi(t) -> V of shape (B, K, H, W)."""

    def __init__(
        self,
        in_channels: int = 3,
        k_channels: int = 8,
        *,
        constrained: bool = True,
    ) -> None:
        super().__init__()
        self.constrained = constrained
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 24, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, k_channels, kernel_size=1),
        )

    def forward(self, raw_terrain: torch.Tensor) -> torch.Tensor:
        v = self.net(raw_terrain)
        return torch.sigmoid(v) if self.constrained else v


class AggregateFeatureMLP(nn.Module):
    """Model #4: Non-spatial aggregate terrain stats + placement coordinates -> MLP."""

    def __init__(self, in_dim: int, out_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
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
        del raw_terrain, placement_grid, analytical_vmap
        return self.net(agg_features)


class DirectSpatialCNN(nn.Module):
    """Model #5: Direct spatial predictor g_theta(x, t) parameter-matched to #7 (±10%)."""

    def __init__(self, out_dim: int = 2) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3 + 4, 36, kernel_size=3, padding=1),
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
            nn.Linear(72 * 4 + 4 * 3, 64),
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


class AnalyticalValueMapSurrogate(nn.Module):
    """Model #6 (H1b baseline): Fixed analytical K-channel map -> shared h_psi."""

    def __init__(self, k_channels: int = 8, out_dim: int = 2) -> None:
        super().__init__()
        self.predictor = DownstreamPredictorH(k_channels=k_channels, out_dim=out_dim)

    def forward(
        self,
        raw_terrain: torch.Tensor,
        placement_grid: torch.Tensor,
        analytical_vmap: torch.Tensor,
        agg_features: torch.Tensor,
    ) -> torch.Tensor:
        del raw_terrain, agg_features
        return self.predictor(placement_grid, analytical_vmap)


class ValueMapSurrogate(nn.Module):
    """Models #7 (proposed), #8 (spatial shuffle), and #9 (unconstrained bottleneck)."""

    def __init__(
        self,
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
        self.predictor = DownstreamPredictorH(k_channels=k_channels, out_dim=out_dim)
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
        """Total-variation spatial smoothness regularizer for constrained #7."""
        if not self.constrained or self._last_vmap is None:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        v = self._last_vmap
        dx = torch.abs(v[:, :, 1:, :] - v[:, :, :-1, :]).mean()
        dy = torch.abs(v[:, :, :, 1:] - v[:, :, :, :-1]).mean()
        return dx + dy


def build_model(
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
        return DirectSpatialCNN(out_dim=out_dim)
    if kind == "analytical_value_map":
        return AnalyticalValueMapSurrogate(k_channels=k_channels, out_dim=out_dim)
    if kind == "learned_value_map":
        return ValueMapSurrogate(
            k_channels=k_channels,
            out_dim=out_dim,
            constrained=True,
            shuffle_spatial=False,
        )
    if kind == "shuffled_value_map":
        return ValueMapSurrogate(
            k_channels=k_channels,
            out_dim=out_dim,
            constrained=True,
            shuffle_spatial=True,
            shuffle_seed=shuffle_seed,
        )
    if kind == "unconstrained_bottleneck":
        return ValueMapSurrogate(
            k_channels=k_channels,
            out_dim=out_dim,
            constrained=False,
            shuffle_spatial=False,
        )
    raise ValueError(f"unsupported model kind: {kind!r}")


def verify_parameter_budget_parity(
    k_channels: int = 8, out_dim: int = 2
) -> tuple[int, int, float]:
    """Verify §8.3: trainable parameters of #5 and #7 are within ±10%."""
    p5 = count_trainable_parameters(DirectSpatialCNN(out_dim=out_dim))
    p7 = count_trainable_parameters(
        ValueMapSurrogate(k_channels=k_channels, out_dim=out_dim)
    )
    rel_diff = abs(p5 - p7) / max(p7, 1)
    if rel_diff > 0.10:
        raise AssertionError(
            f"Parameter budget violation (§8.3): #5={p5}, #7={p7}, diff={rel_diff:.2%}"
        )
    return p5, p7, rel_diff


@dataclass
class DeepEnsembleSurrogate:
    """Deep Ensemble of M independent models with target standardization (§8.4)."""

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
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return (mean_pred, std_pred) in original objective units, shape (N, out_dim)."""
        n = placement_grid.shape[0]
        norm_agg = (agg_features - self.agg_mean) / self.agg_std
        member_preds: list[NDArray[np.float64]] = []
        for model in self.models:
            model.eval()
            chunks: list[NDArray[np.float64]] = []
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                t_raw = torch.from_numpy(raw_terrain[start:end]).to(self.device)
                t_pl = torch.from_numpy(placement_grid[start:end]).to(self.device)
                t_ana = torch.from_numpy(analytical_vmap[start:end]).to(self.device)
                t_agg = torch.from_numpy(norm_agg[start:end]).to(self.device)
                out = model(t_raw, t_pl, t_ana, t_agg).cpu().numpy().astype(np.float64)
                chunks.append(out * self.y_std + self.y_mean)
            member_preds.append(np.vstack(chunks))
        stacked = np.stack(member_preds, axis=0)  # (M, N, out_dim)
        mean = np.mean(stacked, axis=0)
        std = np.std(stacked, axis=0, ddof=0)
        return mean, std


def train_deep_ensemble(
    kind: ModelKind,
    *,
    raw_terrain: NDArray[np.float32],
    placement_grid: NDArray[np.float32],
    analytical_vmap: NDArray[np.float32],
    agg_features: NDArray[np.float32],
    targets: NDArray[np.float32],
    ensemble_size: int = 5,
    k_channels: int = 8,
    epochs: int = 40,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    tv_weight: float = 1e-3,
    seed: int = 0,
    device: torch.device | None = None,
) -> DeepEnsembleSurrogate:
    """Train M ensemble members under identical compute budget (§8.3)."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else device
    )
    y_mean = np.mean(targets, axis=0, keepdims=True).astype(np.float32)
    y_std = np.maximum(np.std(targets, axis=0, keepdims=True), 1e-6).astype(np.float32)
    y_norm = (targets - y_mean) / y_std

    agg_mean = np.mean(agg_features, axis=0, keepdims=True).astype(np.float32)
    raw_agg_std = np.std(agg_features, axis=0, keepdims=True).astype(np.float32)
    agg_std = np.where(raw_agg_std < 1e-6, np.float32(1.0), raw_agg_std)
    agg_norm = (agg_features - agg_mean) / agg_std

    t_raw = torch.from_numpy(raw_terrain).to(dev)
    t_pl = torch.from_numpy(placement_grid).to(dev)
    t_ana = torch.from_numpy(analytical_vmap).to(dev)
    t_agg = torch.from_numpy(agg_norm).to(dev)
    t_y = torch.from_numpy(y_norm).to(dev)

    n = targets.shape[0]
    out_dim = targets.shape[1]
    models: list[nn.Module] = []

    for m in range(ensemble_size):
        member_seed = seed * 1009 + m * 37 + 17
        torch.manual_seed(member_seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(member_seed)
        rng = np.random.default_rng(member_seed)

        model = build_model(
            kind,
            agg_in_dim=agg_features.shape[1],
            k_channels=k_channels,
            out_dim=out_dim,
            shuffle_seed=member_seed + 500,
        ).to(dev)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        model.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                idx_t = torch.from_numpy(idx).to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(t_raw[idx_t], t_pl[idx_t], t_ana[idx_t], t_agg[idx_t])
                loss = F.mse_loss(pred, t_y[idx_t])
                if (
                    isinstance(model, ValueMapSurrogate)
                    and model.constrained
                    and tv_weight > 0.0
                ):
                    loss = loss + tv_weight * model.smoothness_penalty()
                loss.backward()
                optimizer.step()
        model.eval()
        models.append(model)

    return DeepEnsembleSurrogate(
        kind=kind,
        models=models,
        y_mean=y_mean.squeeze(0),
        y_std=y_std.squeeze(0),
        agg_mean=agg_mean,
        agg_std=agg_std,
        device=dev,
    )


def finetune_deep_ensemble(
    pretrained: DeepEnsembleSurrogate,
    *,
    raw_terrain: NDArray[np.float32],
    placement_grid: NDArray[np.float32],
    analytical_vmap: NDArray[np.float32],
    agg_features: NDArray[np.float32],
    targets: NDArray[np.float32],
    epochs: int = 15,
    batch_size: int = 32,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    tv_weight: float = 1e-3,
    seed: int = 0,
) -> DeepEnsembleSurrogate:
    """Fine-tune a cloned copy of a pretrained Deep Ensemble on an online archive (H1c).

    Preserves the pretrained target/feature standardization so output heads stay
    calibrated across iterations, and never mutates the pretrained ensemble in place.
    """
    dev = pretrained.device
    y_mean = pretrained.y_mean.reshape(1, -1).astype(np.float32)
    y_std = pretrained.y_std.reshape(1, -1).astype(np.float32)
    y_norm = (targets - y_mean) / y_std
    agg_norm = (agg_features - pretrained.agg_mean) / pretrained.agg_std

    t_raw = torch.from_numpy(raw_terrain).to(dev)
    t_pl = torch.from_numpy(placement_grid).to(dev)
    t_ana = torch.from_numpy(analytical_vmap).to(dev)
    t_agg = torch.from_numpy(agg_norm).to(dev)
    t_y = torch.from_numpy(y_norm).to(dev)

    n = targets.shape[0]
    out_dim = targets.shape[1]
    k_channels = (
        int(pretrained.models[0].predictor.k_channels)
        if hasattr(pretrained.models[0], "predictor")
        and hasattr(pretrained.models[0].predictor, "k_channels")
        else 8
    )
    models: list[nn.Module] = []

    for m, base_model in enumerate(pretrained.models):
        member_seed = seed * 1009 + m * 37 + 17
        torch.manual_seed(member_seed)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(member_seed)
        rng = np.random.default_rng(member_seed)

        model = build_model(
            pretrained.kind,
            agg_in_dim=agg_features.shape[1],
            k_channels=k_channels,
            out_dim=out_dim,
            shuffle_seed=member_seed + 500,
        ).to(dev)
        state = {k: v.detach().clone() for k, v in base_model.state_dict().items()}
        model.load_state_dict(state)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        model.train()
        for _ in range(epochs):
            perm = rng.permutation(n)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                idx_t = torch.from_numpy(idx).to(dev)
                optimizer.zero_grad(set_to_none=True)
                pred = model(t_raw[idx_t], t_pl[idx_t], t_ana[idx_t], t_agg[idx_t])
                loss = F.mse_loss(pred, t_y[idx_t])
                if (
                    isinstance(model, ValueMapSurrogate)
                    and model.constrained
                    and tv_weight > 0.0
                ):
                    loss = loss + tv_weight * model.smoothness_penalty()
                loss.backward()
                optimizer.step()
        model.eval()
        models.append(model)

    return DeepEnsembleSurrogate(
        kind=pretrained.kind,
        models=models,
        y_mean=pretrained.y_mean.copy(),
        y_std=pretrained.y_std.copy(),
        agg_mean=pretrained.agg_mean.copy(),
        agg_std=pretrained.agg_std.copy(),
        device=dev,
    )
