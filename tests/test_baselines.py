import numpy as np
import pytest

from agents.astar import AStarAgent, plan
from agents.greedy import GreedyAgent
from agents.random_agent import RandomAgent
from env.rover_env import RoverEnv
from env.terrain import Terrain
from experiments.eval_baselines import run_episode


def flat(n=20, rocks=None): # flat no rock terrain
    return Terrain(np.zeros((n, n)), np.zeros((n, n)),
                   np.zeros((n, n), bool) if rocks is None else rocks, 1.0)


def run(agent, terrain, start, goal, **env_kw): 
    env = RoverEnv(size=terrain.height.shape[0], action_mode="move8", **env_kw)
    obs, _ = env.reset(seed=0, options=dict(terrain=terrain, start=start, goal=goal))
    agent.reset(env, seed=0)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(agent.act(obs, env))
        done = term or trunc
    return env, info


def test_astar_straight_diagonal_on_flat_ground():
    path, cost = plan(flat(), (2, 2), (12, 12), tolerance=0)
    assert path[0] == (2, 2) and path[-1] == (12, 12)
    assert len(path) == 11                              # 10 diagonal moves
    assert cost == pytest.approx(10 * np.sqrt(2))


def test_astar_goes_around_a_wall():
    rocks = np.zeros((20, 20), bool); rocks[:15, 10] = True   # wall with a gap at the bottom
    path, _ = plan(flat(rocks=rocks), (5, 2), (5, 18), tolerance=0)
    assert path is not None and not any(rocks[r, c] for r, c in path)
    assert max(r for r, _ in path) >= 15                # went through the gap


def test_astar_reports_unsolvable_map():
    rocks = np.zeros((20, 20), bool); rocks[:, 10] = True     # full wall
    path, cost = plan(flat(rocks=rocks), (5, 2), (5, 18), tolerance=0)
    assert path is None and cost == float("inf")


def test_astar_prefers_cheaper_energy_over_shorter_path():
    # a tall ridge across the middle with a flat pass at row 18
    h = np.zeros((20, 20)); h[:, 10] = 30.0; h[18, 10] = 0.0
    slope = np.zeros((20, 20)); slope[:, 10] = 60.0; slope[18, 10] = 0.0
    t = Terrain(h, slope, np.zeros((20, 20), bool), 1.0)
    path, _ = plan(t, (5, 2), (5, 18), tolerance=0)
    assert (18, 10) in path


def test_astar_agent_reaches_goal_and_matches_plan_cost():
    t = flat()
    env, info = run(AStarAgent(), t, (2, 2), (12, 12))
    assert info["success"]
    _, cost = plan(t, (2, 2), (12, 12), tolerance=env.goal_tolerance)
    assert info["energy_used"] == pytest.approx(cost)


def test_astar_agent_recovers_from_slips():
    # steep ramp makes slips frequent; the agent must replan and still arrive
    n = 20
    h = np.tile(np.arange(n) * 0.6, (n, 1))
    slope = np.full((n, n), 31.0)
    t = Terrain(h, slope, np.zeros((n, n), bool), 1.0)
    env, info = run(AStarAgent(), t, (10, 1), (10, 17), slip_prob=0.3,
                    battery_capacity=1000.0, max_steps=400)
    assert info["success"] and info["slips"] > 0


def test_greedy_reaches_goal_in_open_field():
    env, info = run(GreedyAgent(), flat(), (2, 2), (15, 15))
    assert info["success"]


def test_greedy_navigates_around_a_rock():
    rocks = np.zeros((20, 20), bool); rocks[6:9, 8] = True
    env, info = run(GreedyAgent(), flat(rocks=rocks), (7, 3), (7, 16))
    assert info["success"] and info["blocked"] == 0


def test_random_agent_is_reproducible_and_valid():
    a, b = RandomAgent(), RandomAgent()
    env = RoverEnv(size=20, action_mode="move8"); env.reset(seed=0)
    a.reset(env, seed=3); b.reset(env, seed=3)
    xs = [a.act(None, env) for _ in range(20)]
    ys = [b.act(None, env) for _ in range(20)]
    assert xs == ys and all(0 <= x < env.action_space.n for x in xs)


def test_eval_episode_is_deterministic():
    r1 = run_episode(GreedyAgent(), 10_000)
    r2 = run_episode(GreedyAgent(), 10_000)
    assert r1 == r2
