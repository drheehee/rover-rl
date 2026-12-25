"""Evaluate the baselines on fixed held-out maps and write a results table.

Edit the constants below, then run from the repo root:
    python -m experiments.eval_baselines

Writes results/baseline_episodes.csv (one row per episode) and
results/baseline_table.csv (the summary table).
"""
import csv
import math
from pathlib import Path

import numpy as np

from agents.astar import AStarAgent
from agents.greedy import GreedyAgent
from agents.random_agent import RandomAgent
from env.rover_env import RoverEnv

N_MAPS = 100
FIRST_SEED = 10_000 # eval maps use seeds 10000..10099; train on other seeds

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"


def run_episode(agent, map_seed):
    """
    Returns:
        dict with keys: seed, success (0/1), steps, path_length_m, energy, collisions, unsafe_steps
    """
    env = RoverEnv(action_mode="move8")
    obs, info = env.reset(seed=map_seed)
    agent.reset(env, seed=map_seed)
    done = False
    while not done:
        obs, _, term, trunc, info = env.step(agent.act(obs, env))
        done = term or trunc
    path = np.array(env.path)
    length_m = float(np.hypot(*np.diff(path, axis=0).T).sum() * env.cell_size)
    return dict(seed=map_seed, success=int(info["success"]), steps=env.steps,
                path_length_m=length_m, energy=info["energy_used"],
                collisions=info["blocked"], unsafe_steps=info["unsafe_steps"])


def summarize(rows, astar_by_seed):
    """
    Turns a list of episode dicts into a summary dict with keys:
        success_rate, mean_steps, mean_path_length_m, mean_energy,
        energy_vs_astar, collisions_per_episode, unsafe_steps_per_episode
    """
    ok = [r for r in rows if r["success"]]
    mean = lambda key: float(np.mean([r[key] for r in ok])) if ok else math.nan
    both = [r for r in ok if astar_by_seed.get(r["seed"], {}).get("success")]
    ratio = (float(np.mean([r["energy"] / astar_by_seed[r["seed"]]["energy"] for r in both]))
             if both else math.nan)
    return {
        "success_rate": len(ok) / len(rows),
        "mean_steps": mean("steps"),
        "mean_path_length_m": mean("path_length_m"),
        "mean_energy": mean("energy"),
        "energy_vs_astar": ratio,
        "collisions_per_episode": float(np.mean([r["collisions"] for r in rows])),
        "unsafe_steps_per_episode": float(np.mean([r["unsafe_steps"] for r in rows])),
    }


def fmt(value, kind):
    if isinstance(value, float) and math.isnan(value):
        return "—"
    return {"pct": f"{value:.0%}", "ratio": f"{value:.2f}×",
            "one": f"{value:.1f}", "two": f"{value:.2f}"}[kind]


def write_markdown(table, path):
    columns = [  # (key, header, format)
        ("success_rate", "Success", "pct"),
        ("mean_steps", "Steps", "one"),
        ("mean_path_length_m", "Path (m)", "one"),
        ("mean_energy", "Energy", "one"),
        ("energy_vs_astar", "Energy vs A*", "ratio"),
        ("collisions_per_episode", "Collisions", "two"),
        ("unsafe_steps_per_episode", "Unsafe steps", "two"),
    ]
    header = ["Agent"] + [h for _, h, _ in columns]
    rows = [[name] + [fmt(row[key], kind) for key, _, kind in columns]
            for name, row in table.items()]
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]

    def line(cells):   # first column left-aligned, the rest right-aligned
        padded = [cells[0].ljust(widths[0])] + [c.rjust(w) for c, w in zip(cells[1:], widths[1:])]
        return "| " + " | ".join(padded) + " |"

    divider = "| " + " | ".join(["-" * widths[0]] + ["-" * (w - 1) + ":" for w in widths[1:]]) + " |"
    lines = [
        "# Baseline results", "",
        f"- Maps: {N_MAPS} held-out, seeds {FIRST_SEED} to {FIRST_SEED + N_MAPS - 1}",
        "- Actions: `move8`, default energy model and rock density", "",
        line(header), divider, *[line(r) for r in rows], "",
        "Columns", "",
        "- Success: share of maps where the rover reached the goal",
        "- Steps, Path, Energy: averages over successful episodes only",
        "- Energy vs A*: mean per-map energy ratio on maps both agents solved (lower is better, 1.00x is A*)",
        "- Collisions, Unsafe steps: averages per episode, over all episodes", "",
        "Reproduce with `python -m experiments.eval_baselines`.",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    seeds = range(FIRST_SEED, FIRST_SEED + N_MAPS)
    agents = [RandomAgent(), GreedyAgent(), AStarAgent()]
    episodes = {a.name: [run_episode(a, s) for s in seeds] for a in agents}
    astar_by_seed = {r["seed"]: r for r in episodes["A*"]}

    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "baseline_episodes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", *next(iter(episodes.values()))[0].keys()])
        for name, rows in episodes.items():
            w.writerows([name, *r.values()] for r in rows)

    table = {name: summarize(rows, astar_by_seed) for name, rows in episodes.items()}
    cols = list(next(iter(table.values())).keys())
    with open(RESULTS / "baseline_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["agent", *cols])
        for name, row in table.items():
            w.writerow([name, *[round(row[c], 3) for c in cols]])

    write_markdown(table, DOCS / "baseline_table.md")

    print(f"{N_MAPS} maps, seeds {FIRST_SEED}..{FIRST_SEED + N_MAPS - 1}")
    print(f"{'agent':8}" + "".join(f"{c[:14]:>16}" for c in cols))
    for name, row in table.items():
        print(f"{name:8}" + "".join(f"{row[c]:>16.3f}" for c in cols))