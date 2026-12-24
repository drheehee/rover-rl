import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from env.rover_env import RoverEnv, FORWARD, TURN_LEFT, TURN_RIGHT
from env.terrain import Terrain


def flat_terrain(n=16, rocks=None):
    h = np.zeros((n, n))
    return Terrain(h, np.zeros((n, n)), np.zeros((n, n), bool) if rocks is None else rocks, 1.0)


def ramp_terrain(n=16, rise=1.0):
    """Height increases by `rise` metres per column (east = uphill)."""
    h = np.tile(np.arange(n, dtype=float) * rise, (n, 1))
    slope = np.degrees(np.arctan(np.full((n, n), rise)))
    return Terrain(h, slope, np.zeros((n, n), bool), 1.0)


def make(terrain, start, goal, **kw):
    env = RoverEnv(size=terrain.height.shape[0], **kw)
    env.reset(seed=0, options=dict(terrain=terrain, start=start, goal=goal))
    return env


def test_gymnasium_api_checker():
    check_env(RoverEnv(size=24), skip_render_check=True)
    check_env(RoverEnv(size=24, action_mode="move8"), skip_render_check=True)


def test_observation_shapes_and_bounds():
    env = RoverEnv(size=32, window_radius=2)
    obs, _ = env.reset(seed=1)
    assert env.observation_space.contains(obs)
    assert obs["patch"].shape == (3, 5, 5)
    assert obs["vector"].shape == (8,)


def test_same_seed_same_episode():
    def rollout(seed):
        env = RoverEnv(size=24)
        env.reset(seed=seed)
        rng = np.random.default_rng(0)
        out = []
        for _ in range(30):
            obs, r, *_ = env.step(rng.integers(3))
            out.append((obs["vector"].copy(), r))
        return out
    a, b = rollout(5), rollout(5)
    assert all(np.array_equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b))


def test_turning_changes_heading_and_costs_energy():
    env = make(flat_terrain(), (8, 8), (14, 14))   # heading starts SE (3)
    assert env.heading == 3
    env.step(TURN_LEFT);  assert env.heading == 2
    env.step(TURN_RIGHT); env.step(TURN_RIGHT); assert env.heading == 4
    assert env.battery == pytest.approx(env.battery_capacity - 3 * env.turn_cost)
    assert env.pos == (8, 8)


def test_forward_moves_in_heading_direction_and_diagonal_costs_more():
    env = make(flat_terrain(), (8, 8), (14, 14))
    env.step(FORWARD)                               # SE diagonal
    assert env.pos == (9, 9)
    assert env.stats["energy_used"] == pytest.approx(np.sqrt(2))


def test_uphill_costs_more_than_downhill():
    up = make(ramp_terrain(), (8, 4), (8, 12), action_mode="move8")
    up.step(2)                                      # move east = uphill 1 m
    down = make(ramp_terrain(), (8, 8), (8, 2), action_mode="move8")
    down.step(6)                                    # move west = downhill
    assert up.stats["energy_used"] == pytest.approx(1.0 + 2.0 * 1.0)
    assert down.stats["energy_used"] == pytest.approx(1.0)


def test_rock_blocks_movement():
    rocks = np.zeros((16, 16), bool); rocks[8, 9] = True
    env = make(flat_terrain(rocks=rocks), (8, 8), (14, 14), action_mode="move8")
    _, reward, *_ = env.step(2)
    assert env.pos == (8, 8) and env.stats["blocked"] == 1
    assert reward < -env.collision_penalty + 1e-9


def test_map_edge_blocks_movement():
    env = make(flat_terrain(), (0, 5), (14, 14), action_mode="move8")
    env.step(0)                                     # north off the map
    assert env.pos == (0, 5) and env.stats["blocked"] == 1


def test_slip_stays_in_place_but_spends_energy():
    env = make(ramp_terrain(rise=1.0), (8, 4), (8, 12), action_mode="move8", slip_prob=1.0)
    env.step(2)                                     # 45 deg > slip threshold
    assert env.pos == (8, 4) and env.stats["slips"] == 1
    assert env.stats["energy_used"] > 0


def test_no_slip_when_disabled():
    env = make(ramp_terrain(rise=1.0), (8, 4), (8, 12), action_mode="move8", slip_prob=0.0)
    env.step(2)
    assert env.pos == (8, 5)


def test_unsafe_slope_is_counted():
    env = make(ramp_terrain(rise=1.0), (8, 4), (8, 12), action_mode="move8")
    env.step(2)
    assert env.stats["unsafe_steps"] == 1


def test_battery_depletion_terminates():
    env = make(flat_terrain(), (8, 8), (14, 14), battery_capacity=1.0)
    _, r, terminated, _, info = env.step(TURN_LEFT)
    assert not terminated
    for _ in range(5):
        _, r, terminated, _, info = env.step(TURN_LEFT)
        if terminated: break
    assert terminated and info["depleted"] and not info["success"]


def test_reaching_goal_terminates_with_bonus():
    env = make(flat_terrain(), (8, 8), (8, 11), action_mode="move8")
    terminated, reward = False, 0
    while not terminated:
        _, reward, terminated, _, info = env.step(2)   # keep going east
    assert info["success"] and reward > env.goal_bonus - 5


def test_truncation_at_max_steps():
    env = make(flat_terrain(), (8, 8), (14, 14), max_steps=3)
    for _ in range(3):
        _, _, terminated, truncated, _ = env.step(TURN_LEFT)
    assert truncated and not terminated


def test_goal_direction_in_observation():
    # goal due east, rover facing east -> bearing 0 -> sin 0, cos 1
    env = make(flat_terrain(), (8, 2), (8, 12), action_mode="move8")
    obs, *_ = env.step(2)
    assert obs["vector"][6] == pytest.approx(0.0, abs=1e-6)
    assert obs["vector"][7] == pytest.approx(1.0)


def test_patch_marks_rocks_and_walls():
    rocks = np.zeros((16, 16), bool); rocks[0, 9] = True       # directly east of the start
    t = flat_terrain(rocks=rocks)
    env = RoverEnv(size=16, window_radius=1)
    obs, _ = env.reset(seed=0, options=dict(terrain=t, start=(0, 8), goal=(14, 14)))
    rock = obs["patch"][1]
    assert rock[0].all()            # row above the map edge is "wall"
    assert rock[1, 2] == 1.0        # rock directly east of the rover
    assert rock[1, 1] == 0.0        # the rover's own cell