"""Differential test for the collision resolver.

Claim: the optimised `_resolve_collisions` returns bit-identical positions to the
original pairwise Python implementation, kept below verbatim as the independent
reference (docs/validation-plan.md: independent reference implementation). The
optimisation only prunes pairs that provably cannot collide or overlap, so it must
not change a single bit of any outcome. Non-goal: whether the collision rule itself
is tactically sensible (covered by test_tactical.py).
"""

from __future__ import annotations

import hashlib

import numpy as np

from battlesim.simulation._tactical import _resolve_collisions


def reference_resolve_collisions(
    start: np.ndarray,
    proposed: np.ndarray,
    radii: np.ndarray,
    stable_ids: np.ndarray,
    bounds: tuple[float, float, float, float],
    active: np.ndarray,
) -> np.ndarray:
    velocities = proposed - start
    stop_fraction = np.ones(proposed.shape[0], dtype=np.float64)
    for left in range(start.shape[0]):
        if not active[left]:
            continue
        for right in range(left + 1, start.shape[0]):
            if not active[right]:
                continue
            relative_start = start[right] - start[left]
            relative_velocity = velocities[right] - velocities[left]
            a = float(np.dot(relative_velocity, relative_velocity))
            minimum = float(radii[left] + radii[right])
            if a <= 1e-12 or np.linalg.norm(relative_start) < minimum:
                continue
            b = 2.0 * float(np.dot(relative_start, relative_velocity))
            c = float(np.dot(relative_start, relative_start)) - (minimum * minimum)
            discriminant = (b * b) - (4.0 * a * c)
            if discriminant < 0:
                continue
            collision_time = (-b - np.sqrt(discriminant)) / (2.0 * a)
            if 0.0 <= collision_time <= 1.0:
                safe_time = max(float(collision_time) - 1e-6, 0.0)
                stop_fraction[left] = min(stop_fraction[left], safe_time)
                stop_fraction[right] = min(stop_fraction[right], safe_time)
    resolved = start + (velocities * stop_fraction[:, None])

    for _ in range(4):
        corrections = np.zeros_like(resolved, dtype=np.float64)
        has_overlap = False
        for left in range(resolved.shape[0]):
            if not active[left]:
                continue
            for right in range(left + 1, resolved.shape[0]):
                if not active[right]:
                    continue
                delta = resolved[right] - resolved[left]
                distance = float(np.linalg.norm(delta))
                minimum = float(radii[left] + radii[right])
                if distance >= minimum:
                    continue
                has_overlap = True
                if distance <= 1e-12:
                    digest = hashlib.sha256(
                        f"{min(stable_ids[left], stable_ids[right])}:"
                        f"{max(stable_ids[left], stable_ids[right])}".encode()
                    ).digest()
                    angle = int.from_bytes(digest[:8], "little") / 2**64 * (2 * np.pi)
                    canonical = np.array([np.cos(angle), np.sin(angle)])
                    direction = (
                        canonical
                        if stable_ids[left] < stable_ids[right]
                        else -canonical
                    )
                else:
                    direction = delta / distance
                overlap = minimum - distance
                corrections[left] -= direction * overlap * 0.5
                corrections[right] += direction * overlap * 0.5
        resolved += corrections
        resolved[:, 0] = np.clip(resolved[:, 0], bounds[0], bounds[1])
        resolved[:, 1] = np.clip(resolved[:, 1], bounds[2], bounds[3])
        if not has_overlap:
            break
    return resolved


def _case(rng: np.random.Generator, n: int, spread: float, speed: float):
    start = rng.uniform(0.0, spread, size=(n, 2))
    proposed = start + rng.uniform(-speed, speed, size=(n, 2))
    radii = rng.uniform(0.05, 0.6, size=n)
    stable_ids = rng.permutation(n).astype(np.uint64) + 1
    active = rng.random(n) > 0.15
    bounds = (0.0, spread, 0.0, spread)
    proposed[:, 0] = np.clip(proposed[:, 0], bounds[0], bounds[1])
    proposed[:, 1] = np.clip(proposed[:, 1], bounds[2], bounds[3])
    return start, proposed, radii, stable_ids, bounds, active


def test_optimised_resolver_is_bit_identical_to_the_reference():
    """300 seeded random states from sparse to very crowded, including units that
    start overlapping and inactive (dead) units. Seeds 0..299, n in 2..40.
    """
    rng = np.random.default_rng(12345)
    for index in range(300):
        n = int(rng.integers(2, 41))
        spread = float(rng.choice([1.5, 4.0, 12.0, 60.0]))
        speed = float(rng.choice([0.0, 0.3, 1.0, 3.0]))
        start, proposed, radii, ids, bounds, active = _case(rng, n, spread, speed)

        expected = reference_resolve_collisions(
            start, proposed, radii, ids, bounds, active
        )
        actual = _resolve_collisions(start, proposed, radii, ids, bounds, active)

        assert np.array_equal(expected, actual), index


def test_optimised_resolver_matches_on_coincident_and_touching_units():
    """Edge cases the pruning must not skip: identical positions (direction taken
    from the stable-ID hash), exactly touching circles, and zero velocity.
    """
    start = np.array([[2.0, 2.0], [2.0, 2.0], [3.0, 2.0], [5.0, 5.0]])
    proposed = start.copy()
    radii = np.array([0.5, 0.5, 0.5, 0.5])
    ids = np.array([7, 3, 9, 1], dtype=np.uint64)
    active = np.array([True, True, True, True])
    bounds = (0.0, 10.0, 0.0, 10.0)

    expected = reference_resolve_collisions(start, proposed, radii, ids, bounds, active)
    actual = _resolve_collisions(start, proposed, radii, ids, bounds, active)

    assert np.array_equal(expected, actual)
