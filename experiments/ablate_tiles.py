"""Ablations for semi-gradient Sarsa with tile coding.

  A. designed features on random maps (scored on held-out maps): number of tilings,
     tiles per dimension (tile width), step size alpha, epsilon schedule.
  B. pos features on the fixed map: tiles per dimension and number of tilings, which shows
     the resolution trade-off most directly (coarse tiles blur the map, fine tiles learn slowly).

One setting changes at a time; everything else stays at the default
(8 tilings, 4 tiles per dimension, alpha = 0.2, epsilon = 0.1). It stops after a few minutes; 
run again until it says saved.

Writes docs/tile_ablation.png, docs/tile_resolution_pos.png and docs/tile_ablation_table.md.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.tile_sarsa import DEFAULT, run_all, run_name

N_SEEDS = 5
LAST_CHECKPOINTS = 5 # final metrics average the last few greedy evaluations (less noisy)
GOAL_SUCCESS = 0.9

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"

# Base A: designed features, random maps, scored on held-out maps (50)
BASE_A = dict(mode="random", kind="designed", episodes=2000)
SWEEPS_A = {
    "Tilings": [(str(n), dict(tilings=n)) for n in (1, 2, 4, 8, 16)],
    "Tiles per dim": [(str(n), dict(tiles=n)) for n in (2, 3, 4, 6, 8)],
    "Step size alpha": [(str(a), dict(alpha=a)) for a in (0.05, 0.1, 0.2, 0.4, 0.8)],
    "Epsilon schedule": [
        ("0.3 const", dict(eps=0.3, eps_end=0.3, decay_frac=0.0)),
        ("0.1 const", dict(eps=0.1, eps_end=0.1, decay_frac=0.0)),
        ("0.02 const", dict(eps=0.02, eps_end=0.02, decay_frac=0.0)),
        ("0.5 to 0.02", dict(eps=0.5, eps_end=0.02, decay_frac=0.5)),
        ("0.3 to 0 (80%)", dict(eps=0.3, eps_end=0.0, decay_frac=0.8)),
    ],
    # the best setting from each sweep above, combined (one-at-a-time sweeps do not prove they combine well)
    "Combined": [
        ("default", dict()),
        ("tuned", dict(tilings=16, tiles=6, alpha=0.1, eps=0.5, eps_end=0.02, decay_frac=0.5)),
    ],
}
DEFAULTS_A = {"Tilings": "8", "Tiles per dim": "4", "Step size alpha": "0.2", "Epsilon schedule": "0.1 const",
              "Combined": "default"}

# ----------------------

# Base B: pos features, fixed map, scored on the training map (one 12x12 map)
BASE_B = dict(mode="fixed", kind="pos", episodes=1000)
SWEEPS_B = {
    "Tiles per dim": [(str(n), dict(tiles=n)) for n in (2, 3, 4, 6, 12)],
    "Tilings": [(str(n), dict(tilings=n)) for n in (1, 2, 4, 8, 16)],
}
DEFAULTS_B = {"Tiles per dim": "4", "Tilings": "8"}


def build_jobs():
    """
    Turns the sweeps above into a list of (config, seed) jobs to run, and an index for summarizing results.
    Returns:
        jobs: list of (config, seed) tuples
        index: dict mapping (group, sweep, label) -> list of run names for that
    """
    jobs, index = [], {} # index: (group, sweep, label) -> list of job positions
    for group, base, sweeps in (("A", BASE_A, SWEEPS_A), ("B", BASE_B, SWEEPS_B)):
        for sweep, options in sweeps.items():
            for label, over in options:
                cfg = {**DEFAULT, **base, **over}
                for seed in range(N_SEEDS):
                    key = run_name(cfg, seed)
                    if key not in {run_name(j[0], j[1]) for j in jobs}:
                        jobs.append((cfg, seed))
                index[(group, sweep, label)] = [run_name(cfg, seed) for seed in range(N_SEEDS)]
    return jobs, index


def first_checkpoint(eps, success):
    """
    First checkpoint (every 100 episodes) where the greedy policy reaches GOAL_SUCCESS success rate.
    Returns: float (episode number) or np.nan if never reached.
    """
    hit = np.flatnonzero(success >= GOAL_SUCCESS)
    return float(eps[hit[0]]) if len(hit) else np.nan


def summarize(runs):
    """
    Summarize a list of runs.
    Returns: dict with keys "succ", "ratio", "unsafe", "reach" (each a float array of length N_SEEDS).
    """
    k = LAST_CHECKPOINTS
    succ = np.array([r["eval_success"][-k:].mean() for r in runs])
    ratio = np.array([np.nanmean(r["eval_ratio"][-k:]) if (~np.isnan(r["eval_ratio"][-k:])).any() else np.nan
                      for r in runs])
    unsafe = np.array([r["eval_unsafe"][-k:].mean() for r in runs])
    reach = np.array([first_checkpoint(r["eval_eps"], r["eval_success"]) for r in runs])
    return dict(succ=succ, ratio=ratio, unsafe=unsafe, reach=reach)


def fmt_pm(x, f):
    return "—" if np.isnan(x).all() else f"{f.format(np.nanmean(x))} ± {f.format(np.nanstd(x))}"


def write_markdown(rows, path):
    header = ["Sweep", "Setting", "Success", "Energy vs A*", "Unsafe steps", "Eps to 90%"]
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]

    def line(cells):
        left = [c.ljust(w) for c, w in zip(cells[:2], widths[:2])]
        right = [c.rjust(w) for c, w in zip(cells[2:], widths[2:])]
        return "| " + " | ".join(left + right) + " |"

    divider = "| " + " | ".join(["-" * w for w in widths[:2]] + ["-" * (w - 1) + ":" for w in widths[2:]]) + " |"
    lines = [
        "# Tile coding ablations", "",
        f"- **A (designed features, random maps):** {BASE_A['episodes']} episodes, scored on 50 held-out maps",
        f"- **B (pos features, fixed map):** {BASE_B['episodes']} episodes, scored on the training map",
        f"- **Runs:** {N_SEEDS} seeds per row; one setting changes at a time, the rest stay at "
        "8 tilings, 4 tiles per dim, alpha=0.2, epsilon=0.1 (constant)", "",
        line(header), divider, *[line(r) for r in rows], "",
        "**Columns**", "",
        f"- **Success, Energy vs A\\\\*, Unsafe steps:** greedy policy, averaged over the last {LAST_CHECKPOINTS} "
        "checkpoints (mean ± std over seeds). 1.00 energy is as good as A\\\\*",
        f"- **Eps to 90%:** first checkpoint (every 100 episodes) with at least {GOAL_SUCCESS:.0%} greedy success; "
        "the number in brackets is how many seeds got there", "",
        "`*` marks the default setting. Reproduce with `python -m experiments.ablate_tiles`.",
    ]
    path.write_text("\\n".join(lines) + "\\n")


def sweep_axes(ax_col, results_for, labels, title, default, metric_rows):
    x = np.arange(len(labels))
    for ax, (key, ylabel) in zip(ax_col, metric_rows):
        m = np.array([np.nanmean(results_for[l][key]) if (~np.isnan(results_for[l][key])).any() else np.nan for l in labels])
        sd = np.array([np.nanstd(results_for[l][key]) if (~np.isnan(results_for[l][key])).any() else 0 for l in labels])
        ax.errorbar(x, m, yerr=sd, marker="o", capsize=3, color="tab:orange")
        ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20 if len(max(labels, key=len)) > 5 else 0)
        d = labels.index(default)
        ax.axvline(d, color="gray", ls=":", lw=1)
        ax.set_ylabel(ylabel); ax.grid(alpha=0.3)
    ax_col[0].set_title(title)


if __name__ == "__main__":
    jobs, index = build_jobs()
    results = run_all(jobs)
    if results is None:
        raise SystemExit(0)
    by_name = {run_name(cfg, seed): results[i] for i, (cfg, seed) in enumerate(jobs)}

    rows, summaries = [], {}
    for group, sweeps, defaults in (("A", SWEEPS_A, DEFAULTS_A), ("B", SWEEPS_B, DEFAULTS_B)):
        for sweep, options in sweeps.items():
            for label, _ in options:
                s = summarize([by_name[n] for n in index[(group, sweep, label)]])
                summaries[(group, sweep, label)] = s
                got = ~np.isnan(s["reach"])
                eps_txt = f"{s['reach'][got].mean():.0f} ({got.sum()}/{N_SEEDS})" if got.any() else f"never (0/{N_SEEDS})"
                mark = "*" if label == defaults[sweep] else ""
                name = ("A: " if group == "A" else "B: ") + sweep
                rows.append([name, label + mark, f"{s['succ'].mean():.0%} ± {s['succ'].std():.0%}",
                             fmt_pm(s["ratio"], "{:.2f}"), fmt_pm(s["unsafe"], "{:.2f}"), eps_txt])
    DOCS.mkdir(parents=True, exist_ok=True)
    write_markdown(rows, DOCS / "tile_ablation_table.md")
    for r in rows:
        print(f"{r[0]:22}{r[1]:16}{r[2]:>13}{r[3]:>14}{r[4]:>14}{r[5]:>16}")

    # ---- figure A ----
    fig, ax = plt.subplots(2, len(SWEEPS_A), figsize=(19, 6.5))
    for col, (sweep, options) in enumerate(SWEEPS_A.items()):
        labels = [l for l, _ in options]
        res = {l: summaries[("A", sweep, l)] for l in labels}
        sweep_axes(ax[:, col], res, labels, sweep, DEFAULTS_A[sweep],
                   [("reach", "episodes to 90% held-out success"), ("ratio", "energy vs A* (1 = A*)")])
        ax[1, col].axhline(1.0, color="k", ls="--", lw=1)
    fig.suptitle("Ablations: designed features on random maps (dotted line = default), "
                 f"{N_SEEDS} seeds, mean ± std. Final success is about 100% everywhere, see the table", y=1.0)
    fig.tight_layout()
    fig.savefig(DOCS / "tile_ablation.png", dpi=110, bbox_inches="tight")

    # ---- figure B ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for a, (sweep, options) in zip(ax, SWEEPS_B.items()):
        labels = [l for l, _ in options]
        res = {l: summaries[("B", sweep, l)] for l in labels}
        sweep_axes([a], res, labels, f"pos features, fixed map: {sweep}", DEFAULTS_B[sweep],
                   [("reach", "episodes to 90% greedy success")])
        for i, l in enumerate(labels):
            n_ok = int((~np.isnan(res[l]["reach"])).sum())
            if n_ok < N_SEEDS:
                a.annotate(f"{n_ok}/{N_SEEDS} reached", (i, np.nanmean(res[l]["reach"]) if n_ok else 0),
                           textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
        a.set_xlabel(sweep)
    fig.tight_layout()
    fig.savefig(DOCS / "tile_resolution_pos.png", dpi=110, bbox_inches="tight")
    print("\nsaved docs/tile_ablation.png, docs/tile_resolution_pos.png and docs/tile_ablation_table.md")
