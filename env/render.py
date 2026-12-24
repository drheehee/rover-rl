"""Plotting helpers for RoverEnv (matplotlib)."""
import numpy as np

# Arrow (d_col, d_row-in-image) for each heading, drawn on an image whose y axis points down.
_ARROW = {0: (0, -1), 1: (1, -1), 2: (1, 0), 3: (1, 1),
          4: (0, 1), 5: (-1, 1), 6: (-1, 0), 7: (-1, -1)}


def plot_episode(env, ax=None, title=None):
    """Draw terrain, rocks, start/goal, the path so far and the rover's heading."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))
    t = env.terrain
    ax.imshow(t.height, cmap="terrain")
    rr, cc = np.nonzero(t.rocks)
    ax.scatter(cc, rr, s=10, c="crimson", marker="s", label="rock")

    path = np.array(env.path)
    ax.plot(path[:, 1], path[:, 0], "-", color="black", lw=1.8, label="path")
    ax.scatter(*path[0][::-1], s=80, c="limegreen", edgecolors="k", zorder=3, label="start")
    ax.scatter(*env.goal[::-1], s=160, c="gold", marker="*", edgecolors="k", zorder=3, label="goal")
    r, c = env.pos
    dx, dy = _ARROW[env.heading]
    ax.arrow(c, r, 2.5 * dx, 2.5 * dy, head_width=1.8, color="white", zorder=4)
    ax.scatter(c, r, s=50, c="white", edgecolors="k", zorder=5, label="rover")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title or f"step {env.steps}, battery {max(env.battery, 0):.0f}")
    ax.legend(loc="upper right", fontsize=7)
    return ax


def render_rgb(env):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
    plot_episode(env, ax)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img