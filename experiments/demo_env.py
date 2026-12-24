"""Run a random agent and a simple greedy agent on the same map and save a picture."""
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

from env.rover_env import RoverEnv, DIRS
from env.render import plot_episode

SEED = 0

ROOT = Path(__file__).resolve().parents[1]   # repo root
RESULTS = ROOT / "results"

def run_random(seed):
    env = RoverEnv(action_mode="turn")
    env.reset(seed=seed)
    done = False
    while not done:
        _, _, term, trunc, _ = env.step(env.action_space.sample())
        done = term or trunc
    return env


def run_greedy(seed):
    """Always steps to the free neighbour closest to the goal, avoiding 
    cells it has already visited."""
    env = RoverEnv(action_mode="move8")
    env.reset(seed=seed)
    visits, done, info = {}, False, {}
    while not done:
        r, c = env.pos
        best, best_score = 0, np.inf
        for a, (dr, dc) in enumerate(DIRS):
            nr, nc = r + dr, c + dc
            if not (0 <= nr < env.size and 0 <= nc < env.size) or env.terrain.rocks[nr, nc]:
                continue
            score = np.hypot(env.goal[0] - nr, env.goal[1] - nc) + 3.0 * visits.get((nr, nc), 0)
            if score < best_score:
                best, best_score = a, score
        visits[env.pos] = visits.get(env.pos, 0) + 1
        _, _, term, trunc, info = env.step(best)
        done = term or trunc
    return env, info


if __name__ == "__main__":
    matplotlib.use("Agg")
    rand_env = run_random(SEED)
    greedy_env, info = run_greedy(SEED)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    plot_episode(rand_env, ax[0], f"Random agent: {rand_env.steps} steps, "
                 f"battery left {max(rand_env.battery, 0):.0f}")
    plot_episode(greedy_env, ax[1], f"Greedy agent: {greedy_env.steps} steps, "
                 f"battery left {max(greedy_env.battery, 0):.0f}, success={info['success']}")
    plt.tight_layout()

    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "episodes.png"
    plt.savefig(out, dpi=110)
    print(f"saved {out.relative_to(ROOT)} \n")
    print("greedy:", {k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items()
                      if k in ("success", "energy_used", "blocked", "unsafe_steps", "slips", "battery")})