"""Training and evaluation harness for semi-gradient Sarsa with tile coding.

Two settings, both on small 12x12 maps (same terrain parameters as train_tabular.py):
  fixed   every episode uses ONE map (like the tabular experiment)
  random  every episode uses a NEW random map; the greedy policy is tested on held-out
          maps it has never seen (seeds 10000+), which is where generalisation shows up

This file is used in experiments/compare_features.py and
experiments/ablate_tiles.py for the actual experiments. Every (config, seed) run is
cached in results/tile_runs/, so reruns and interrupted sweeps pick up where they left off.
"""
import functools
import time
from pathlib import Path

import numpy as np

from agents.astar import AStarAgent
from agents.features import make_features
from agents.semi_gradient_sarsa import SemiGradientSarsa
from env.rover_env import RoverEnv

# --- environment (same map family as train_tabular.py) ---
SIZE = 12
HEIGHT_RANGE = 6.0
ROCK_DENSITY = 0.10
MAX_STEPS = 120
FIXED_MAP_SEED, FIXED_START, FIXED_GOAL = 5, (1, 1), (SIZE - 2, SIZE - 2)
EVAL_FIRST_SEED, N_EVAL_MAPS = 10_000, 50 # held-out maps
TRAIN_SEED_BASE = 100_000 # training maps never overlap the eval seeds

GAMMA = 0.99
EVAL_EVERY = 100 # episodes between greedy evaluations

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "results" / "tile_runs"

DEFAULT = dict(mode="random", kind="designed", tiles=4, tilings=8, alpha=0.2,
               eps=0.1, eps_end=0.1, decay_frac=0.0, episodes=2000)


def make_env():
    return RoverEnv(size=SIZE, height_range=HEIGHT_RANGE, rock_density=ROCK_DENSITY, action_mode="move8", max_steps=MAX_STEPS)


def map_spec(seed):
    """Start (top-left area) and goal (bottom-right area) for a random map.
    Returns: tuple of (start, goal), each a (row, col) tuple."""
    rng = np.random.default_rng(seed + 12_345)
    start = tuple(int(v) for v in rng.integers(1, 4, size=2))
    goal = tuple(int(v) for v in rng.integers(SIZE - 4, SIZE - 1, size=2))
    return start, goal


def reset_map(env, map_seed):
    start, goal = map_spec(map_seed)
    return env.reset(seed=map_seed, options=dict(start=start, goal=goal))


def reset_fixed(env, terrain=None):
    opts = dict(start=FIXED_START, goal=FIXED_GOAL)
    if terrain is None:
        return env.reset(seed=FIXED_MAP_SEED, options=opts)
    return env.reset(options=dict(terrain=terrain, **opts))


def astar_energy(env):
    """Energy A* uses on the map currently loaded in env (None if unsolvable).
    Returns (float or None): energy used by A* to reach the goal, or None if no path exists."""
    ref = make_env()
    ref.reset(options=dict(terrain=env.terrain, start=env.pos, goal=env.goal))
    agent = AStarAgent(unsafe_cost=ref.unsafe_penalty / ref.energy_weight)
    agent.reset(ref)
    obs, done = ref._obs(), False
    while not done:
        obs, _, term, trunc, info = ref.step(agent.act(obs, ref))
        done = term or trunc
    return info["energy_used"] if info["success"] else None


@functools.lru_cache(maxsize=None)
def eval_maps():
    """First N_EVAL_MAPS solvable held-out maps: [(seed, A* energy), ...]."""
    env, maps, seed = make_env(), [], EVAL_FIRST_SEED
    while len(maps) < N_EVAL_MAPS:
        reset_map(env, seed)
        e = astar_energy(env)
        if e is not None:
            maps.append((seed, e))
        seed += 1
    return tuple(maps)


@functools.lru_cache(maxsize=None)
def fixed_astar_energy():
    env = make_env()
    reset_fixed(env)
    return astar_energy(env)


def greedy_episode(env, agent, feats, obs):
    done = False
    while not done:
        idx = feats.idx(env, obs)
        obs, _, term, trunc, info = env.step(agent.act(idx, greedy=True))
        done = term or trunc
    return info


def evaluate(env, agent, feats, mode, terrain=None):
    """Greedy policy on the held-out maps (random) or on the fixed map.
    Returns: (success rate, mean energy / A* energy over successes, mean unsafe steps)."""
    if mode == "fixed":
        obs, _ = reset_fixed(env, terrain)
        info = greedy_episode(env, agent, feats, obs)
        ratio = info["energy_used"] / fixed_astar_energy() if info["success"] else np.nan
        return float(info["success"]), ratio, float(info["unsafe_steps"])
    succ, ratios, unsafe = [], [], []
    for seed, ref_energy in eval_maps():
        obs, _ = reset_map(env, seed)
        info = greedy_episode(env, agent, feats, obs)
        succ.append(info["success"]); unsafe.append(info["unsafe_steps"])
        if info["success"]:
            ratios.append(info["energy_used"] / ref_energy)
    return float(np.mean(succ)), (float(np.mean(ratios)) if ratios else np.nan), float(np.mean(unsafe))


def run_name(cfg, seed):
    c = {**DEFAULT, **cfg}
    return (f"{c['mode']}_{c['kind']}_w{c['tiles']}_t{c['tilings']}_a{c['alpha']}"
            f"_e{c['eps']}-{c['eps_end']}-{c['decay_frac']}_n{c['episodes']}_s{seed}")


def train(cfg, seed):
    c = {**DEFAULT, **cfg}
    env = make_env()
    feats = make_features(c["kind"], c["tiles"], c["tilings"])
    agent = SemiGradientSarsa(
        feats.size, c["tilings"], alpha=c["alpha"], gamma=GAMMA, epsilon=c["eps"],
        epsilon_end=c["eps_end"], decay_episodes=int(c["decay_frac"] * c["episodes"]), seed=seed)

    terrain = None
    if c["mode"] == "fixed":
        reset_fixed(env)
        terrain = env.terrain

    n = c["episodes"]
    log = {k: np.zeros(n) for k in ("ret", "success", "unsafe", "steps")}
    ev = {k: [] for k in ("eps", "success", "ratio", "unsafe")}

    def do_eval(ep):
        s, r, u = evaluate(env, agent, feats, c["mode"], terrain)
        ev["eps"].append(ep); ev["success"].append(s); ev["ratio"].append(r); ev["unsafe"].append(u)

    for ep in range(n):
        if ep % EVAL_EVERY == 0:
            do_eval(ep)
        agent.set_episode(ep)
        if c["mode"] == "fixed":
            obs, _ = reset_fixed(env, terrain)
        else:
            obs, _ = reset_map(env, TRAIN_SEED_BASE + seed * 1_000_000 + ep)
        idx = feats.idx(env, obs)
        a = agent.act(idx)
        total, done = 0.0, False
        while not done:
            obs, r, term, trunc, info = env.step(a)
            idx2 = feats.idx(env, obs)
            a2 = agent.act(idx2)
            agent.update(idx[a], r, idx2[a2], term)
            idx, a = idx2, a2
            total += r
            done = term or trunc
        log["ret"][ep], log["success"][ep] = total, info["success"]
        log["unsafe"][ep], log["steps"][ep] = info["unsafe_steps"], env.steps
    do_eval(n)
    return {**log, **{f"eval_{k}": np.array(v) for k, v in ev.items()}}


def run_cached(cfg, seed):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (run_name(cfg, seed) + ".npz")
    if path.exists():
        return dict(np.load(path))
    out = train(cfg, seed)
    np.savez(path, **out)
    return out


def moving_average(x, window):
    return np.convolve(x, np.ones(window) / window, mode="valid")


def run_all(jobs, budget_s=240):
    """Run (cfg, seed) jobs, skipping cached ones, for at most ~budget_s seconds.
    Returns {(index): result} for every job once all are done, else None. Just rerun the
    script to continue: finished runs are loaded from results/tile_runs/."""
    start, results, missing = time.time(), {}, 0
    for i, (cfg, seed) in enumerate(jobs):
        path = CACHE / (run_name(cfg, seed) + ".npz")
        if path.exists():
            results[i] = dict(np.load(path))
        elif time.time() - start < budget_s:
            results[i] = run_cached(cfg, seed)
            print(f"  [{len(results)}/{len(jobs)}] {run_name(cfg, seed)}", flush=True)
        else:
            missing += 1
    if missing:
        print(f"\n{missing} of {len(jobs)} runs still to do: run the same command again to continue.")
        return None
    return results
