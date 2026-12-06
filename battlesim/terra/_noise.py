#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

@author: gparkes

This file contains perlin noise functions for terra.
"""

import numpy as np
from numba import njit  # type: ignore[attr-defined]  # numba: 型情報なし


@njit
def _noise_at(noise, row: int, column: int) -> float:
    """Read `noise` as flat C-order memory, wrapping past the end of the buffer.

    Rows and columns are swapped relative to the array's shape on non-square maps,
    so positions can pass the end of a row or of the whole array. Reading by flat
    position keeps every value that lay inside the buffer; numba does not check
    bounds, and reading beyond the buffer returned arbitrary memory.
    """
    rows, columns = noise.shape
    position = (row * columns + column) % (rows * columns)
    return noise[position // columns, position % columns]


@njit
def smooth_noise(
    noise, x: int, y: int, noisewidth: int = 100, noiseheight: int = 100
) -> float:
    """Determines some smooth noise at point [x, y]"""
    # get fractional part
    fractX = x - int(x)
    fractY = y - int(y)
    # wrap
    x1 = (int(x) + noisewidth) % noisewidth
    y1 = (int(y) + noiseheight) % noiseheight
    # neighbor values
    x2 = (x1 + noisewidth - 1) % noisewidth
    y2 = (y1 + noiseheight - 1) % noiseheight
    # smooth the noise with bilinear interpolation
    val = 0.0
    val += fractX * fractY * _noise_at(noise, y1, x1)
    val += (1 - fractX) * fractY * _noise_at(noise, y1, x2)
    val += fractX * (1 - fractY) * _noise_at(noise, y2, x1)
    val += (1 - fractX) * (1 - fractY) * _noise_at(noise, y2, x2)
    return val


@njit
def turbulence(noise, x: int, y: int, size: int, dim_x: int, dim_y: int) -> float:
    """Adds turbulence at point [x, y]"""
    val = 0.0
    init_size = float(size)
    size_f = float(size)
    while size_f >= 1:
        val += smooth_noise(noise, x / size_f, y / size_f, dim_x, dim_y) * size_f
        size_f /= 2.0
    return 128 * val / init_size


@njit
def _create_perlin_from_noise(base_noise, new_noise, scale: int):
    dim_x, dim_y = base_noise.shape
    for x in range(dim_x):
        for y in range(dim_y):
            new_noise[x, y] = turbulence(base_noise, x, y, scale, dim_x, dim_y)
    return new_noise


def create_perlin_map(
    dim_x: int,
    dim_y: int,
    scale: int = 30,
    rng: np.random.Generator | None = None,
):
    """Defines a perlin map with turbulence (upgrade on gauss map)

    It's recommended that scale is an integer close to 30% of one of the map dimensions.
    For example dims (100, 100) look nice with scale in the range [20, 50]

    Too high and there is no difference, too low and there is pixellized localities.

    """
    generator = np.random.default_rng() if rng is None else rng
    base_noise = generator.random((dim_x, dim_y))
    new_noise = np.empty((dim_x, dim_y))
    return _create_perlin_from_noise(base_noise, new_noise, scale)
