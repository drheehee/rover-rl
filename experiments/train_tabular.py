"""Tabular Q-learning vs Sarsa on one small fixed rover map.

State = grid cell (row, col). Tabular methods cannot generalise between maps, so
every episode uses the same terrain; the point is to check that the environment and
reward are learnable, and to compare the two algorithms.

Writes results/tabular_runs.csv (final greedy policy per run) and
docs/tabular_learning_curves.png.
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents.astar import AStarAgent
from agents.tabular import QLearningAgent, SarsaAgent
from env.rover_env import RoverEnv

# --- the small map ---
SIZE = 12
MAP_SEED = 5
HEIGHT_RANGE = 6.0 # metres; gives a map where about a third of the cells are steep
ROCK_DENSITY = 0.10
START, GOAL = (1, 1), (SIZE - 2, SIZE - 2)
MAX_STEPS = 200

# --- learning ---
EPISODES = 2000
ALPHA, GAMMA, EPSILON = 0.1, 0.99, 0.1
N_SEEDS = 5
SMOOTH = 50 # moving-average window for the curves

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DOCS = ROOT / "results", ROOT / "docs"


def make_env():
    env = RoverEnv(size=SIZE, height_range=HEIGHT_RANGE, rock_density=ROCK_DENSITY,
                   action_mode="move8", max_steps=MAX_STEPS)
    env.reset(seed=MAP_SEED, options=dict(start=START, goal=GOAL))
    return env, env.terrain


def reset_same_map(env, terrain):
    return env.reset(options=dict(terrain=terrain, start=START, goal=GOAL))


def state_of(env):
    """
    Returns (int): the state index corresponding to the rover's current position.
    """
    return env.pos[0] * env.size + env.pos[1]


def train(agent_cls, seed):
    """
    Trains an agent of the specified class on the fixed map.
    Returns (agent, log): the trained agent and a dictionary of training logs.
    """
    env, terrain = make_env()
    agent = agent_cls(SIZE * SIZE, env.action_space.n, ALPHA, GAMMA, EPSILON, seed=seed)
    log = {k: np.zeros(EPISODES) for k in ("return", "success", "unsafe", "steps")}

    for ep in range(EPISODES):
        reset_same_map(env, terrain)
        s = state_of(env)
        a = agent.act(s)
        total, done = 0.0, False
        while not done:
            _, r, terminated, truncated, info = env.step(a)
            s_next = state_of(env)
            a_next = agent.act(s_next) # Sarsa needs A' before the update
            agent.update(s, a, r, s_next, a_next, terminated)
            s, a = s_next, a_next
            total += r
            done = terminated or truncated
        log["return"][ep] = total
        log["success"][ep] = info["success"]
        log["unsafe"][ep] = info["unsafe_steps"]
        log["steps"][ep] = env.steps
    return agent, log


def run_greedy(env, terrain, choose_action):
    """Play one episode with choose_action(obs) and no exploration.
    Returns a dict with keys: success (0/1), steps, energy, unsafe, ret (total reward)."""
    obs, _ = reset_same_map(env, terrain)
    total, done = 0.0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(choose_action(obs))
        total += r
        done = terminated or truncated
    return dict(success=int(info["success"]), steps=env.steps, energy=info["energy_used"],
                unsafe=info["unsafe_steps"], ret=total)


def moving_average(x, window):
    """Returns a moving average of x with the specified window size."""
    return np.convolve(x, np.ones(window) / window, mode="valid")


if __name__ == "__main__":
    env, terrain = make_env()
    # Price an unsafe step in energy units exactly as the reward does, so A* is a fair reference.
    astar = AStarAgent(unsafe_cost=env.unsafe_penalty / env.energy_weight)
    obs, _ = reset_same_map(env, terrain)
    astar.reset(env)
    ref = run_greedy(env, terrain, lambda obs: astar.act(obs, env))
    print(f"A* reference on this map: success={ref['success']} steps={ref['steps']} "
          f"energy={ref['energy']:.1f} unsafe={ref['unsafe']} return={ref['ret']:.1f}")

    algos = [SarsaAgent, QLearningAgent]
    logs, runs = {}, []
    for cls in algos:
        logs[cls.name] = []
        for seed in range(N_SEEDS):
            agent, log = train(cls, seed)
            logs[cls.name].append(log)
            res = run_greedy(env, terrain, lambda obs: agent.act(state_of(env), greedy=True))
            runs.append(dict(algo=cls.name, seed=seed, **res))
            print(f"{cls.name:10} seed {seed}: greedy success={res['success']} steps={res['steps']} "
                  f"energy={res['energy']:.1f} unsafe={res['unsafe']}")

    # ---- results table ----
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "tabular_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(runs[0].keys()))
        w.writeheader(); w.writerows(runs)

    print(f"\n{'algo':11}{'greedy success':>16}{'greedy energy':>15}"
          f"{'train unsafe/ep':>17}{'train return':>14}{'eps to 90%':>12}")
    for cls in algos:
        name = cls.name
        mine = [r for r in runs if r["algo"] == name]
        last = slice(-200, None)                                   # last 200 training episodes
        unsafe = np.mean([l["unsafe"][last].mean() for l in logs[name]])
        ret = np.mean([l["return"][last].mean() for l in logs[name]])
        to90 = []
        for l in logs[name]:
            ma = moving_average(l["success"], SMOOTH)
            hit = np.flatnonzero(ma >= 0.9)
            to90.append(hit[0] + SMOOTH if len(hit) else np.nan)
        print(f"{name:11}{np.mean([r['success'] for r in mine]):>16.0%}"
              f"{np.mean([r['energy'] for r in mine]):>15.1f}{unsafe:>17.2f}{ret:>14.1f}"
              f"{np.nanmean(to90):>12.0f}")

    # ---- learning curves ----
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
    colors = {"Sarsa": "tab:blue", "Q-learning": "tab:orange"}
    panels = [("return", "Return per episode"), ("success", "Success rate during training"),
              ("unsafe", "Unsafe steps per episode")]
    for a, (key, title) in zip(ax, panels):
        for name, runs_log in logs.items():
            curves = np.array([moving_average(l[key], SMOOTH) for l in runs_log])
            x = np.arange(curves.shape[1]) + SMOOTH
            m, sd = curves.mean(0), curves.std(0)
            a.plot(x, m, color=colors[name], label=name)
            a.fill_between(x, m - sd, m + sd, color=colors[name], alpha=0.2)
        if key == "return":
            a.axhline(ref["ret"], color="k", ls="--", lw=1, label="A* (reference)")
        a.set_title(title); a.set_xlabel("episode"); a.grid(alpha=0.3)
    ax[0].legend()
    fig.suptitle(f"Tabular control, {N_SEEDS} seeds (mean ± std, {SMOOTH}-episode moving average), "
                 f"alpha={ALPHA}, epsilon={EPSILON}", y=1.02)
    fig.tight_layout()
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "tabular_learning_curves.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    print(f"\nsaved {out.relative_to(ROOT)} and results/tabular_runs.csv")
