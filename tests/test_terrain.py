import numpy as np
from env import generate_terrain, compute_slope, Terrain


def test_same_seed_same_terrain():
    a = generate_terrain(np.random.default_rng(0))
    b = generate_terrain(np.random.default_rng(0))
    assert np.array_equal(a.height, b.height)
    assert np.array_equal(a.rocks, b.rocks)


def test_different_seed_different_terrain():
    a = generate_terrain(np.random.default_rng(0))
    b = generate_terrain(np.random.default_rng(1))
    assert not np.array_equal(a.height, b.height)


def test_flat_ground_has_zero_slope():
    assert np.allclose(compute_slope(np.zeros((8, 8))), 0.0)


def test_known_ramp_slope():
    # rises 1 m per 1 m cell in x -> 45 degrees
    ramp = np.tile(np.arange(8, dtype=float), (8, 1))
    assert np.allclose(compute_slope(ramp, 1.0), 45.0)


def test_start_and_goal_are_clear():
    t = generate_terrain(np.random.default_rng(3), rock_density=0.5,
                         start=(5, 5), goal=(58, 58))
    assert not t.rocks[5, 5] and not t.rocks[58, 58]
