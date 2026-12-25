"""Baseline 3: greedy goal-seeking with local obstacle avoidance.

Uses only what the rover could sense: its own position, the goal, and the
egocentric patch (rocks and slope in the 8 neighbouring cells). It steps to the
neighbour that is closest to the goal, with penalties for steep cells and for
cells it has already visited (otherwise it oscillates in front of obstacles).
Works in action_mode="move8".
"""
import numpy as np

from env.rover_env import DIRS


class GreedyAgent:
    name = "Greedy"

    def __init__(self, slope_weight=2.0, revisit_weight=3.0):
        self.slope_weight, self.revisit_weight = slope_weight, revisit_weight
        self.visits = {}

    def reset(self, env, seed=None):
        if env.action_mode != "move8":
            raise ValueError("GreedyAgent needs action_mode='move8'")
        self.visits = {}

    def act(self, obs, env):
        """
        Action selection: step to the free neighbour that is closest to the goal,
        with penalties for steep cells and for cells that have already been visited.
        Returns: action index corresponding to the chosen neighbour.
        """
        R = env.radius
        slope_patch, rock_patch = obs["patch"][0], obs["patch"][1]
        r, c = env.pos
        self.visits[(r, c)] = self.visits.get((r, c), 0) + 1

        best, best_score = 0, np.inf
        for a, (dr, dc) in enumerate(DIRS):
            if rock_patch[R + dr, R + dc] > 0.5: # rock or map edge
                continue
            nr, nc = r + dr, c + dc
            dist = np.hypot(env.goal[0] - nr, env.goal[1] - nc)
            score = (dist
                     + self.slope_weight * slope_patch[R + dr, R + dc]
                     + self.revisit_weight * self.visits.get((nr, nc), 0))
            if score < best_score:
                best, best_score = a, score
        return best
