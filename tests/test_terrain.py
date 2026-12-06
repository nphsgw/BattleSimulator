#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 10 16:17:14 2019

@author: gparkes
"""

from typing import Any, cast

import numpy as np
import pytest

# import local
import battlesim as bsm
from battlesim.terra import Terrain
from battlesim.terra._noise import create_perlin_map


def test_define_terrain():
    """Define Terrain properties."""
    _ = bsm.Terrain()
    # test with bad settings.
    with pytest.raises(TypeError):
        bsm.Terrain(cast(Any, "hello"))
    with pytest.raises(TypeError):
        bsm.Terrain(cast(Any, 42))
    with pytest.raises(TypeError):
        bsm.Terrain((0, 10, 0, 10), cast(Any, "hello"), "contour")
    with pytest.raises(AttributeError):
        bsm.Terrain((0, 10, 0, 10), 0.1, cast(Any, 42))
    with pytest.raises(AttributeError):
        bsm.Terrain(cast(Any, (0, 10, 0)), 0.1, "contour")
    with pytest.raises(TypeError):
        bsm.Terrain((0, 10, 0, 10), -1, "contour")
    with pytest.raises(AttributeError):
        bsm.Terrain((0, -1, 0, 10), 0.1, "contour")
    with pytest.raises(AttributeError):
        bsm.Terrain((0, 10, 0, -1), 0.1, "contour")
    with pytest.raises(TypeError):
        bsm.Terrain(cast(Any, (0, [0, 1], "hi", 10)), 0.1, "contour")
    with pytest.raises(AttributeError):
        bsm.Terrain((0, 10, 0, 10), 0.1, cast(Any, "hello contour boy"))
    with pytest.raises(ValueError, match="dtype"):
        bsm.Terrain(dtype="unsupported")

    bsm.Terrain((0, 10, 0, 10), 0.1, None)


def test_terrain_attributes():
    """Testing attributes."""
    T = bsm.Terrain()

    assert T.Z_ is None, "Z_ should be undefined at this stage"
    assert isinstance(T.bounds_, tuple), "dim_ should be a tuple"
    assert len(T.bounds_) == 4, "dim_ should be of length 4"
    assert isinstance(T.res_, float), "resolution must be float"
    assert isinstance(T.form_, str), "form_ must be of type str"
    assert T.form_ in [None, "grid", "contour"], "form_ must be None, grid or contour"


def test_generate():
    """Testing the terrain generation."""
    T = bsm.Terrain()
    # good
    T.generate()
    assert T.Z_ is not None

    flat = bsm.Terrain(form=None)
    flat.generate()
    assert flat.Z_ is not None
    assert (flat.Z_ == 0).all(), "form=None should produce a flat terrain"

    with pytest.raises(TypeError):
        T.generate(cast(Any, "hello"))
    with pytest.raises(TypeError):
        T.generate(cast(Any, 42))
    # generate with function that does not have 2 parameters

    # generate with function that does not pass 2 numpy arrays


def test_generate_accepts_function_on_new_terrain():
    terrain = bsm.Terrain((0, 4, 0, 2), 1.0, "contour")

    terrain.generate(lambda x, y: x + y)

    assert terrain.Z_ is not None
    assert terrain.Z_.shape == (4, 2)
    assert np.isfinite(terrain.Z_).all()


def test_generate_normalizes_constant_function_to_flat_terrain():
    terrain = bsm.Terrain((0, 4, 0, 2), 1.0, "grid")

    terrain.generate(lambda x, y: np.full_like(x, 7.0))

    assert terrain.Z_ is not None
    assert np.array_equal(terrain.Z_, np.zeros((4, 2)))


@pytest.mark.parametrize("shape", [(110, 130), (30, 60), (4, 9)])
def test_terrain_taller_than_wide_is_finite_and_repeatable(
    shape: tuple[int, int],
) -> None:
    """Regression: dim_y > dim_x read beyond the noise buffer (numba has no bounds check).

    Before the fix every seed gave NaN heights in 40 of 40 runs and repeats could differ.
    Stale values are left on the heap between runs, as a real process would.
    Claim: docs/simulation-rules.md seed reproducibility. Non-goal: terrain realism.
    """
    dim_x, dim_y = shape

    def generate(seed: int) -> np.ndarray:
        terrain = Terrain((0.0, dim_x / 10, 0.0, dim_y / 10), res=0.1, form="contour")
        heights = terrain.generate(rng=np.random.default_rng(seed)).Z_
        assert heights is not None
        return heights

    for seed in range(5):
        first = generate(seed)
        stale = [np.full((dim_x, dim_y + 7), 1e308) for _ in range(5)]
        del stale
        second = generate(seed)

        assert first.shape == shape
        assert np.isfinite(first).all()
        np.testing.assert_array_equal(first, second)
        assert first.min() == 0.0
        assert first.max() == 1.0


@pytest.mark.parametrize("shape", [(6, 6), (9, 4), (12, 5)])
def test_terrain_values_inside_the_buffer_are_unchanged(
    shape: tuple[int, int],
) -> None:
    """Rules 1.1 terrain must not move: square and wider maps stay bit-identical.

    Independent reference: the pre-fix formula in plain Python, reading flat C-order
    memory as numba's unchecked `noise[row, column]` did. Every position stays inside
    the buffer for these shapes, which the assertion below checks.
    Detects: swapping to `noise[x, y]` or per-axis wrapping, both of which would move
    results without a rules version change.
    """
    dim_x, dim_y = shape
    scale = max(dim_x // 3, 1)
    base = np.random.default_rng(7).random(shape)
    flat = base.ravel()

    def read(row: int, column: int) -> float:
        position = row * dim_y + column
        assert position < flat.size
        return float(flat[position])

    def smooth(x: float, y: float) -> float:
        fx, fy = x - int(x), y - int(y)
        x1, y1 = (int(x) + dim_x) % dim_x, (int(y) + dim_y) % dim_y
        x2, y2 = (x1 + dim_x - 1) % dim_x, (y1 + dim_y - 1) % dim_y
        return (
            fx * fy * read(y1, x1)
            + (1 - fx) * fy * read(y1, x2)
            + fx * (1 - fy) * read(y2, x1)
            + (1 - fx) * (1 - fy) * read(y2, x2)
        )

    expected = np.empty(shape)
    for x in range(dim_x):
        for y in range(dim_y):
            total, size = 0.0, float(scale)
            while size >= 1:
                total += smooth(x / size, y / size) * size
                size /= 2.0
            expected[x, y] = 128 * total / scale

    actual = create_perlin_map(dim_x, dim_y, scale, np.random.default_rng(7))

    np.testing.assert_array_equal(actual, expected)
