"""Victory-grounded objective aggregation for surrogate v2 (docs/surrogate-v2-design.md)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from battlesim.contracts import BattleResult
from experiments.surrogate_v1.metrics import (
    additive_epsilon_indicator,
    holm_adjust,
    hypervolume_2d,
    igd_plus,
    pareto_front_indices,
    pareto_regret,
    spearman_rho,
    vargha_delaney_a12,
    wilcoxon_signed_rank_two_sided,
)
from experiments.surrogate_v2.config import INITIAL_TEAM_DURABILITY_3V3


def aggregate_candidate_objectives_v2(
    results: Sequence[BattleResult],
    *,
    focal_team_id: int = 0,
    max_ticks: int = 80,
    initial_durability: float = INITIAL_TEAM_DURABILITY_3V3,
) -> dict[str, float]:
    """Aggregate CRN outcomes into victory-grounded objectives (all higher=better).

    Defeat and undecided trials receive the worst-case value on victory-conditioned
    secondary objectives so degenerate fast-loss or zero-damage-loss solutions cannot
    occupy Pareto endpoints.
    """
    if not results:
        raise ValueError("results must not be empty")
    n = len(results)
    sole_wins = 0
    undecided = 0
    stalemates = 0
    decisive_speeds: list[float] = []
    victory_preservations: list[float] = []
    win_damage_avoided: list[float] = []
    net_durability_margins: list[float] = []
    raw_damage_avoided: list[float] = []
    raw_speeds: list[float] = []

    for res in results:
        is_win = res.winner_team_ids == (focal_team_id,)
        if is_win:
            sole_wins += 1
        if not res.decided:
            undecided += 1
        if res.termination_reason.value == "stalemate":
            stalemates += 1

        focal = next(t for t in res.teams if t.team_id == focal_team_id)
        enemies = [t for t in res.teams if t.team_id != focal_team_id]
        focal_rem = focal.remaining_hp + focal.remaining_armor
        enemy_rem = sum(t.remaining_hp + t.remaining_armor for t in enemies)

        if is_win:
            decisive_speeds.append(-float(res.ticks))
            victory_preservations.append(focal_rem / max(initial_durability, 1e-9))
            win_damage_avoided.append(-float(focal.damage_received))
        else:
            decisive_speeds.append(-float(max_ticks))
            victory_preservations.append(0.0)
            win_damage_avoided.append(-float(initial_durability))

        net_durability_margins.append(
            (focal_rem - enemy_rem) / max(initial_durability, 1e-9)
        )
        raw_damage_avoided.append(-float(focal.damage_received))
        raw_speeds.append(-float(res.ticks))

    return {
        "win_rate": sole_wins / n,
        "decisive_speed": float(np.mean(decisive_speeds)),
        "victory_preservation": float(np.mean(victory_preservations)),
        "win_damage_avoided": float(np.mean(win_damage_avoided)),
        "net_durability_margin": float(np.mean(net_durability_margins)),
        "damage_avoided_raw": float(np.mean(raw_damage_avoided)),
        "speed_neg_ticks_raw": float(np.mean(raw_speeds)),
        "undecided_rate": undecided / n,
        "stalemate_rate": stalemates / n,
    }


__all__ = [
    "additive_epsilon_indicator",
    "aggregate_candidate_objectives_v2",
    "holm_adjust",
    "hypervolume_2d",
    "igd_plus",
    "pareto_front_indices",
    "pareto_regret",
    "spearman_rho",
    "vargha_delaney_a12",
    "wilcoxon_signed_rank_two_sided",
]
