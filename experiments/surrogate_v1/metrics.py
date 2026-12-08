"""Multi-objective, surrogate quality, and statistical test metrics (§4.2, §9, §10)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from battlesim.contracts import BattleResult

# --- Objective aggregation (§4.2) -----------------------------------------------


def aggregate_candidate_objectives(
    results: Sequence[BattleResult],
    *,
    focal_team_id: int = 0,
) -> dict[str, float]:
    """Aggregate CRN trial outcomes into candidate-level objectives (all higher=better).

    Win rate strictly follows §4.2: sole wins of focal_team_id divided by ALL trials
    including timeout, stalemate, and mutual_destruction.
    """
    if not results:
        raise ValueError("results must not be empty")
    n = len(results)
    sole_wins = 0
    survival_rates: list[float] = []
    hp_fractions: list[float] = []
    damage_dealt_list: list[float] = []
    damage_avoided_list: list[float] = []
    speed_scores: list[float] = []
    exchange_ratios: list[float] = []
    undecided_count = 0

    for res in results:
        if res.winner_team_ids == (focal_team_id,):
            sole_wins += 1
        if not res.decided:
            undecided_count += 1
        focal = next(team for team in res.teams if team.team_id == focal_team_id)
        enemy_damage = sum(
            team.damage_dealt for team in res.teams if team.team_id != focal_team_id
        )
        survival_rates.append(focal.remaining_units / max(focal.initial_units, 1))
        hp_fractions.append(focal.remaining_hp)
        damage_dealt_list.append(focal.damage_dealt)
        damage_avoided_list.append(-focal.damage_received)
        # Higher = faster battle completion (negative ticks)
        speed_scores.append(-float(res.ticks))
        if focal.force_exchange_ratio is not None and math.isfinite(
            focal.force_exchange_ratio
        ):
            exchange_ratios.append(focal.force_exchange_ratio)
        else:
            exchange_ratios.append(focal.damage_dealt / max(enemy_damage, 1.0))

    return {
        "win_rate": sole_wins / n,
        "survival_rate": float(np.mean(survival_rates)),
        "remaining_hp": float(np.mean(hp_fractions)),
        "damage_dealt": float(np.mean(damage_dealt_list)),
        "damage_avoided": float(np.mean(damage_avoided_list)),
        "speed_neg_ticks": float(np.mean(speed_scores)),
        "force_exchange_ratio": float(np.mean(exchange_ratios)),
        "undecided_rate": undecided_count / n,
    }


# --- Multi-objective optimization metrics (§9.3, §10) ---------------------------


def pareto_front_indices(points: NDArray[np.float64]) -> NDArray[np.intp]:
    """Return indices of non-dominated points (all objectives maximized)."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.array([], dtype=np.intp)
    n = pts.shape[0]
    is_nd = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_nd[i]:
            continue
        # Point j dominates i iff all(pts[j] >= pts[i]) and any(pts[j] > pts[i])
        ge = np.all(pts >= pts[i], axis=1)
        gt = np.any(pts > pts[i], axis=1)
        if np.any(ge & gt):
            is_nd[i] = False
    return np.flatnonzero(is_nd)


def hypervolume_2d(
    points: NDArray[np.float64],
    reference_point: tuple[float, float],
) -> float:
    """Exact 2-D hypervolume for maximization problems above reference_point."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        return 0.0
    ref_x, ref_y = float(reference_point[0]), float(reference_point[1])
    valid = pts[(pts[:, 0] > ref_x) & (pts[:, 1] > ref_y)]
    if valid.shape[0] == 0:
        return 0.0
    nd = valid[pareto_front_indices(valid)]
    # Sort descending by first objective; second objective is then strictly ascending.
    order = np.argsort(-nd[:, 0])
    sorted_nd = nd[order]
    hv = 0.0
    prev_y = ref_y
    for x, y in sorted_nd:
        if y > prev_y:
            hv += (float(x) - ref_x) * (float(y) - prev_y)
            prev_y = float(y)
    return float(hv)


def igd_plus(
    approx_front: NDArray[np.float64],
    reference_front: NDArray[np.float64],
) -> float:
    """Inverted Generational Distance Plus (Ishibuchi et al., 2015) for maximization."""
    approx = np.asarray(approx_front, dtype=np.float64)
    ref = np.asarray(reference_front, dtype=np.float64)
    if approx.size == 0 or ref.size == 0:
        return float("inf")
    # For maximization, shortfall from ref point z to approx point a is max(z - a, 0).
    diffs = np.maximum(ref[:, None, :] - approx[None, :, :], 0.0)
    dists = np.linalg.norm(diffs, axis=2)
    return float(np.mean(np.min(dists, axis=1)))


def additive_epsilon_indicator(
    approx_front: NDArray[np.float64],
    reference_front: NDArray[np.float64],
) -> float:
    """Additive epsilon indicator I_eps+ (maximization: lower is better, <=0 dominates)."""
    approx = np.asarray(approx_front, dtype=np.float64)
    ref = np.asarray(reference_front, dtype=np.float64)
    if approx.size == 0 or ref.size == 0:
        return float("inf")
    # Smallest eps such that for every z in ref there exists a in approx with a + eps >= z.
    per_pair = np.max(ref[:, None, :] - approx[None, :, :], axis=2)
    return float(np.max(np.min(per_pair, axis=1)))


def uniform_2d_weights(count: int = 21) -> NDArray[np.float64]:
    """Fixed 2-D weight vectors summing to 1."""
    if count < 2:
        raise ValueError("weight count must be at least 2")
    w0 = np.linspace(0.0, 1.0, count, dtype=np.float64)
    return np.column_stack([w0, 1.0 - w0])


def pareto_regret(
    approx_front: NDArray[np.float64],
    reference_front: NDArray[np.float64],
    *,
    norm_min: tuple[float, float],
    norm_max: tuple[float, float],
    weights: NDArray[np.float64] | None = None,
    augmented_rho: float = 0.05,
) -> float:
    """Pareto regret via augmented Tchebycheff scalarization (§9.3)."""
    approx = np.asarray(approx_front, dtype=np.float64)
    ref = np.asarray(reference_front, dtype=np.float64)
    if approx.size == 0 or ref.size == 0:
        return float("inf")
    w = (
        uniform_2d_weights(21)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    lo = np.asarray(norm_min, dtype=np.float64)
    hi = np.asarray(norm_max, dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)
    approx_n = (approx - lo) / span
    ref_n = (ref - lo) / span
    ideal = np.ones(2, dtype=np.float64)

    def _aug_tcheb(pts_n: NDArray[np.float64]) -> NDArray[np.float64]:
        # Lower is better (distance to normalized ideal point [1, 1]).
        gap = np.maximum(ideal[None, :] - pts_n, 0.0)
        # Shape: (num_weights, num_pts)
        weighted = w[:, None, :] * gap[None, :, :]
        return np.max(weighted, axis=2) + augmented_rho * np.sum(
            gap[None, :, :], axis=2
        )

    best_ref = np.min(_aug_tcheb(ref_n), axis=1)
    best_approx = np.min(_aug_tcheb(approx_n), axis=1)
    return float(np.mean(np.maximum(best_approx - best_ref, 0.0)))


def objective_diversity_spread(
    approx_front: NDArray[np.float64],
    *,
    norm_min: tuple[float, float],
    norm_max: tuple[float, float],
) -> float:
    """Higher-is-better objective-space coverage & spacing diversity for H3(ii).

    Measures normalized Pareto arc span plus mean unique nearest-neighbor distance
    (purely non-dominated points so duplicates cannot inflate diversity).
    """
    pts = np.asarray(approx_front, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    nd = pts[pareto_front_indices(pts)]
    if nd.shape[0] < 2:
        return 0.0
    lo = np.asarray(norm_min, dtype=np.float64)
    hi = np.asarray(norm_max, dtype=np.float64)
    norm = (nd - lo) / np.maximum(hi - lo, 1e-12)
    order = np.argsort(norm[:, 0])
    ordered = norm[order]
    diffs = np.diff(ordered, axis=0)
    step_lengths = np.linalg.norm(diffs, axis=1)
    total_span = float(np.linalg.norm(ordered[-1] - ordered[0]))
    evenness = 1.0 / (1.0 + float(np.std(step_lengths)))
    return float(total_span * evenness)


# --- Surrogate quality metrics (§10) --------------------------------------------


def rankdata_average(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Average ranks (1-based) for ties, matching scipy.stats.rankdata."""
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(arr.shape[0], dtype=np.float64)
    i = 0
    n = arr.shape[0]
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def spearman_rho(
    x: Sequence[float] | NDArray[np.float64], y: Sequence[float] | NDArray[np.float64]
) -> float:
    """Spearman rank correlation coefficient."""
    rx = rankdata_average(np.asarray(x, dtype=np.float64))
    ry = rankdata_average(np.asarray(y, dtype=np.float64))
    dx = rx - np.mean(rx)
    dy = ry - np.mean(ry)
    denom = float(np.linalg.norm(dx) * np.linalg.norm(dy))
    if denom <= 0.0:
        return 0.0
    return float(np.dot(dx, dy) / denom)


def brier_score(y_true: NDArray[np.float64], y_prob: NDArray[np.float64]) -> float:
    return float(np.mean((np.asarray(y_prob) - np.asarray(y_true)) ** 2))


def expected_calibration_error(
    y_true: NDArray[np.float64],
    y_prob: NDArray[np.float64],
    *,
    num_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) on [0, 1] probabilities."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == num_bins - 1 else yp < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(
                float(np.mean(yt[mask])) - float(np.mean(yp[mask]))
            )
    return float(ece)


def pairwise_dominance_accuracy(
    y_true: NDArray[np.float64],
    y_pred: NDArray[np.float64],
) -> float:
    """Agreement of pairwise Pareto dominance relations between true and predicted."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = yt.shape[0]
    if n < 2:
        return 1.0

    def _rel(a: NDArray[np.float64], b: NDArray[np.float64]) -> int:
        if np.all(a >= b) and np.any(a > b):
            return 1
        if np.all(b >= a) and np.any(b > a):
            return -1
        return 0

    correct = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            if _rel(yt[i], yt[j]) == _rel(yp[i], yp[j]):
                correct += 1
    return correct / total


# --- Statistical tests (§9.1, §9.2) ---------------------------------------------


def vargha_delaney_a12(
    x: Sequence[float] | NDArray[np.float64],
    y: Sequence[float] | NDArray[np.float64],
) -> float:
    """Vargha-Delaney A12 effect size P(X > Y) + 0.5 P(X == Y)."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.size == 0 or ay.size == 0:
        raise ValueError("samples must not be empty")
    diff = ax[:, None] - ay[None, :]
    greater = float(np.sum(diff > 0))
    ties = float(np.sum(diff == 0))
    return (greater + 0.5 * ties) / (ax.size * ay.size)


@dataclass(frozen=True)
class HypothesisTestResult:
    statistic: float
    p_value: float
    a12: float
    median_diff: float
    n_pairs: int


def wilcoxon_signed_rank_two_sided(
    x: Sequence[float] | NDArray[np.float64],
    y: Sequence[float] | NDArray[np.float64],
) -> HypothesisTestResult:
    """Two-sided paired Wilcoxon signed-rank test (normal approx with tie correction)."""
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if ax.shape != ay.shape or ax.size == 0:
        raise ValueError("paired samples must have equal non-empty length")
    diffs = ax - ay
    a12 = vargha_delaney_a12(ax, ay)
    med = float(np.median(diffs))
    nz = diffs[diffs != 0.0]
    n = int(nz.size)
    if n == 0:
        return HypothesisTestResult(0.0, 1.0, a12, med, int(ax.size))
    abs_nz = np.abs(nz)
    ranks = rankdata_average(abs_nz)
    w_plus = float(np.sum(ranks[nz > 0]))
    w_minus = float(np.sum(ranks[nz < 0]))
    stat = min(w_plus, w_minus)
    mean_w = n * (n + 1) / 4.0
    # Tie correction for variance
    _, counts = np.unique(abs_nz, return_counts=True)
    tie_term = float(np.sum(counts * (counts**2 - 1)))
    var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_term) / 24.0
    if var_w <= 0.0:
        return HypothesisTestResult(stat, 1.0, a12, med, int(ax.size))
    z = (abs(w_plus - mean_w) - 0.5) / math.sqrt(var_w)
    p_val = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return HypothesisTestResult(
        stat, float(np.clip(p_val, 0.0, 1.0)), a12, med, int(ax.size)
    )


def holm_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return ()
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return tuple(adjusted)


def estimate_required_runs_wilcoxon(
    *,
    target_a12: float = 0.71,
    alpha: float = 0.05,
    family_size: int = 12,
    target_power: float = 0.80,
    simulations: int = 1500,
    seed: int = 42,
) -> tuple[int, float]:
    """Monte Carlo power calculation for paired Wilcoxon under worst-case Holm alpha.

    Maps A12 to Gaussian location shift d = sqrt(2) * Phi^{-1}(A12) for paired
    differences, returning (required_runs, achieved_power).
    """
    # Inverse standard normal via binary search using erfc.
    lo, hi = 0.0, 5.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        cdf = 0.5 * math.erfc(-mid / math.sqrt(2.0))
        if cdf < target_a12:
            lo = mid
        else:
            hi = mid
    shift = 0.5 * (lo + hi) * math.sqrt(2.0)
    eff_alpha = alpha / max(family_size, 1)
    rng = np.random.default_rng(seed)

    for n_runs in range(15, 120):
        draws = rng.normal(loc=shift, scale=1.0, size=(simulations, n_runs))
        rejections = 0
        for row in draws:
            res = wilcoxon_signed_rank_two_sided(row, np.zeros_like(row))
            if res.p_value < eff_alpha and res.median_diff > 0:
                rejections += 1
        power = rejections / simulations
        if power >= target_power:
            return n_runs, power
    return 120, 0.0
