"""
Grid world where each cell holds height (metres), slope (degrees), and rock (bool) data. 
Terrain is generated procedurally using fractal noise for the heightmap, 
gradient computation for slope, and random scattering for rocks. 
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter


@dataclass
class Terrain:
    height: np.ndarray   # (H, W) elevation in metres
    slope: np.ndarray    # (H, W) slope angle in degrees
    rocks: np.ndarray    # (H, W) bool, True = rock (obstacle)
    cell_size: float     # metres per grid cell


def generate_heightmap(rng, size=64, octaves=4, base_sigma=8.0,
                       persistence=0.5, height_range=10.0):
    """Fractal terrain from layers of Gaussian-smoothed white noise.

    Each octave smooths fresh noise with a smaller sigma (finer detail)
    and a smaller amplitude (persistence), then all octaves are summed.

    Returns: np.ndarray (size, size), elevation of every cell in metres, rescaled to [0, height_range].
    """
    height = np.zeros((size, size))
    sigma, amplitude = base_sigma, 1.0
    for _ in range(octaves):
        noise = rng.standard_normal((size, size))
        layer = gaussian_filter(noise, sigma=sigma, mode="reflect")
        layer /= layer.std() + 1e-9 # equalize layers before weighting
        height += amplitude * layer
        sigma = max(sigma / 2.0, 0.5)
        amplitude *= persistence
    # rescale to [0, height_range] metres
    height -= height.min()
    height *= height_range / (height.max() + 1e-9)
    return height


def compute_slope(height, cell_size=1.0):
    """Slope angle (degrees) from the elevation gradient.
    
    Returns: np.ndarray (size, size), slope angle of every cell in degrees from 0 to 90"""
    dz_dy, dz_dx = np.gradient(height, cell_size)
    return np.degrees(np.arctan(np.hypot(dz_dx, dz_dy)))


def scatter_rocks(rng, shape, density=0.05, keep_clear=(), clear_radius=3):
    """Random obstacle mask. Cells within clear_radius of any (row, col)
    in keep_clear (e.g. start and goal) are never rocks.
    
    Returns: np.ndarray (shape) bool, True = rock (obstacle)"""
    rocks = rng.random(shape) < density
    rows, cols = np.indices(shape)
    for r, c in keep_clear:
        rocks[(rows - r) ** 2 + (cols - c) ** 2 <= clear_radius ** 2] = False
    return rocks


def generate_terrain(rng, size=64, cell_size=1.0, height_range=10.0,
                     rock_density=0.05, start=None, goal=None, **kwargs):
    """Build a full Terrain. `rng` should be a np.random.Generator
    (e.g. env.np_random inside a Gymnasium reset).
    
    Returns: Terrain(height, slope, rocks, cell_size)"""
    height = generate_heightmap(rng, size=size, height_range=height_range, **kwargs)
    slope = compute_slope(height, cell_size)
    clear = [p for p in (start, goal) if p is not None]
    rocks = scatter_rocks(rng, height.shape, rock_density, keep_clear=clear)
    return Terrain(height, slope, rocks, cell_size)
