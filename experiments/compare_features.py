"""Semi-gradient Sarsa with tile coding, comparing three feature sets
(pos, raw, designed) on a fixed map and on random maps (tested on held-out maps).

Writes docs/tile_features_curves.png and docs/tile_features_table.md.
"""
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.tile_sarsa import moving_average, run_all

KINDS = ["pos", "raw", "designed"]
SETTINGS = {"fixed": 1000, "random": 2000} # mode -> training episodes
N_SEEDS = 5
SMOOTH = 50
GOAL_SUCCESS = 0.9

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
COLORS = {"pos": "tab:blue", "raw": "tab:green", "designed": "tab:orange"}
LABELS = {"pos": "pos (row, col)", "raw": "raw (6 inputs)", "designed": "designed (local)"}


def first_checkpoint(eps, success, threshold):
    """
    First checkpoint (every 100 episodes) where the greedy policy reaches threshold success rate.
    Returns: float (episode number) or np.nan if never reached.
    """
    hit = np.flatnonzero(success >= threshold)
    return float(eps[hit[0]]) if len(hit) else np.nan


def band(ax, x, curves, key, label=None):
    m, sd = np.nanmean(curves, 0), np.nanstd(curves, 0)
    ax.plot(x, m, color=COLORS[key], label=label)
    ax.fill_between(x, m - sd, m + sd, color=COLORS[key], alpha=0.18)


def write_markdown(rows, path):
    header = ["Setting", "Features", "Final success", "Energy vs A*", "Unsafe steps", "Eps to 90% success"]
    widths = [max(len(r[i]) for r in [header] + rows) for i in range(len(header))]

    def line(cells):
        left = [c.ljust(w) for c, w in zip(cells[:2], widths[:2])]
        right = [c.rjust(w) for c, w in zip(cells[2:], widths[2:])]
        return "| " + " | ".join(left + right) + " |"

    divider = "| " + " | ".join(["-" * w for w in widths[:2]] + ["-" * (w - 1) + ":" for w in widths[2:]]) + " |"
    lines = [
        "# Semi-gradient Sarsa with tile coding: feature sets", "",
        f"- **Settings:** `fixed` = one 12x12 map ({SETTINGS['fixed']} episodes); "
        f"`random` = a new random map every episode ({SETTINGS['random']} episodes), "
        "scored on 50 held-out maps",
        f"- **Runs:** {N_SEEDS} seeds per row, 8 tilings, 4 tiles per dimension, alpha=0.2, epsilon=0.1 (constant)", "",
        line(header), divider, *[line(r) for r in rows], "",
        "**Columns**", "",
        "- **Final success, Energy vs A\\\\*:** greedy policy after training (mean ± std over seeds). "
        "Energy is relative to A\\\\* on the maps the policy solved, so 1.00 is as good as A\\\\*",
        f"- **Eps to {GOAL_SUCCESS:.0%} success:** first checkpoint (checked every 100 episodes) where the greedy policy "
        "reaches that success rate; in brackets, how many seeds got there", "",
        "Reproduce with `python -m experiments.compare_features`.",
    ]
    path.write_text("\\n".join(lines) + "\\n")


if __name__ == "__main__":
    jobs = [(dict(mode=m, kind=k, episodes=n), seed)
            for m, n in SETTINGS.items() for k in KINDS for seed in range(N_SEEDS)]
    results = run_all(jobs)
    if results is None:
        raise SystemExit(0)

    def runs_for(mode, kind):
        return [results[i] for i, (cfg, _) in enumerate(jobs) if cfg["mode"] == mode and cfg["kind"] == kind]

    rows = []
    for mode in SETTINGS:
        for kind in KINDS:
            rs = runs_for(mode, kind)
            succ = np.array([r["eval_success"][-1] for r in rs])
            ratio = np.array([r["eval_ratio"][-1] for r in rs])
            reach = np.array([first_checkpoint(r["eval_eps"], r["eval_success"], GOAL_SUCCESS) for r in rs])
            got = ~np.isnan(reach)
            eps_txt = f"{reach[got].mean():.0f} ({got.sum()}/{len(rs)})" if got.any() else f"never (0/{len(rs)})"
            ratio_txt = (f"{np.nanmean(ratio):.2f} ± {np.nanstd(ratio):.2f}" if (~np.isnan(ratio)).any() else "—")
            unsafe = np.array([r["eval_unsafe"][-1] for r in rs])
            rows.append([mode, kind, f"{succ.mean():.0%} ± {succ.std():.0%}", ratio_txt,
                         f"{unsafe.mean():.2f} ± {unsafe.std():.2f}", eps_txt])
            print(f"{mode:7}{kind:9} success {succ.mean():.2f}±{succ.std():.2f}  ratio {ratio_txt:12} "
                  f"unsafe {unsafe.mean():.2f}  eps->90%: {eps_txt}")
    DOCS.mkdir(parents=True, exist_ok=True)
    write_markdown(rows, DOCS / "tile_features_table.md")

    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    for kind in KINDS:
        rs = runs_for("fixed", kind)
        for a, key, title in ((ax[0, 0], "success", "Fixed map: training success"),
                              (ax[0, 1], "ret", "Fixed map: training return")):
            curves = np.array([moving_average(r[key], SMOOTH) for r in rs])
            band(a, np.arange(curves.shape[1]) + SMOOTH, curves, kind, LABELS[kind])
            a.set_title(title)
        rs = runs_for("random", kind)
        eps = rs[0]["eval_eps"]
        band(ax[1, 0], eps, np.array([r["eval_success"] for r in rs]), kind, LABELS[kind])
        band(ax[1, 1], eps, np.array([r["eval_ratio"] for r in rs]), kind, LABELS[kind])
    ax[1, 0].set_title("Random maps: greedy success on 50 held-out maps")
    ax[1, 1].set_title("Random maps: held-out energy vs A* (1.0 = A*)")
    ax[1, 1].axhline(1.0, color="k", ls="--", lw=1)
    ax[1, 0].set_ylim(-0.02, 1.02)
    for a in ax.flat:
        a.set_xlabel("episode"); a.grid(alpha=0.3)
    ax[0, 0].legend(loc="lower right")
    fig.suptitle(f"Semi-gradient Sarsa + tile coding, {N_SEEDS} seeds (mean ± std)", y=1.0)
    fig.tight_layout()
    fig.savefig(DOCS / "tile_features_curves.png", dpi=110, bbox_inches="tight")
    print("\nsaved docs/tile_features_curves.png and docs/tile_features_table.md")
