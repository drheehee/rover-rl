"""Feature sets for semi-gradient Sarsa. Every feature set provides returns active weight 
indices for each action. The feature sets are:

    idx(env, obs)  ->  int array (n_actions, n_tilings)

Row a lists the active weight indices for the pair (state, action a), so the action
value is q(s, a) = sum(w[idx[a]])  (a linear function of binary features).

Three sets:
  pos       tile coding over (row, col) only. Map-specific: it can only memorise
            which cells are good on the ONE map it trained on.
  raw       tile coding over the whole vector observation (position, battery, goal
            distance, goal bearing). More inputs, so many more tiles to learn.
  designed  hand-designed features of "what happens if I step in direction a":
            slope, rock and climb of the target cell, how well direction a lines up
            with the goal, plus goal distance and battery. No absolute position and no
            action id, so what is learned on one map carries over to other maps.
"""
import math

import numpy as np

from agents.tile_coding import TileCoder
from env.rover_env import DIRS

N_ACTIONS = 8
_DR, _DC = DIRS[:, 0], DIRS[:, 1]
_ACTION_ANGLE = np.arange(N_ACTIONS) * math.pi / 4     # 0 = north, clockwise positive
_ACTIONS = np.arange(N_ACTIONS)


class _StateTiles:
    """Tile coding over a few entries of obs['vector']; action id is hashed in so each
    action has its own weights."""
    cols, lows, highs = (), (), ()

    def __init__(self, tiles_per_dim=4, n_tilings=8, size=2 ** 18, seed=0):
        self.n_tilings, self.size = n_tilings, size
        self.coder = TileCoder(self.lows, self.highs, tiles_per_dim, n_tilings, size, seed)

    def idx(self, env, obs):
        """
        Args:
            env: RoverEnv instance, used for its radius to index the patch
            obs: observation dict, used for its vector and patch
        Returns: int array of shape (n_actions, n_tilings), each in [0, size)
        """
        x = obs["vector"][list(self.cols)].astype(float)
        return self.coder.active(np.tile(x, (N_ACTIONS, 1)), extra=_ACTIONS)

# state only sets

class PosTiles(_StateTiles):
    name = "pos"
    cols, lows, highs = (0, 1), (0, 0), (1, 1)


class RawTiles(_StateTiles):
    name = "raw"
    # row, col, battery, goal distance, sin(goal bearing), cos(goal bearing)
    cols = (0, 1, 4, 5, 6, 7)
    lows, highs = (0, 0, 0, 0, -1, -1), (1, 1, 1, 1, 1, 1)

# action set

class DesignedTiles:
    name = "designed"
    # slope, rock, climb, alignment with goal, goal distance, battery
    lows, highs = (0, 0, -1, -1, 0, 0), (1, 1, 1, 1, 1, 1)

    def __init__(self, tiles_per_dim=4, n_tilings=8, size=2 ** 18, seed=0):
        self.n_tilings, self.size = n_tilings, size
        self.coder = TileCoder(self.lows, self.highs, tiles_per_dim, n_tilings, size, seed)

    def idx(self, env, obs):
        """
        Args:
            env: RoverEnv instance, used for its radius to index the patch
            obs: observation dict, used for its vector and patch
        Returns: int array of shape (n_actions, n_tilings), each in [0, size)
        """
        R = env.radius
        patch, vec = obs["patch"], obs["vector"]
        slope = patch[0][R + _DR, R + _DC] # steepness of the cell each action enters
        rock = patch[1][R + _DR, R + _DC] # 1 if that cell is a rock or the map edge
        climb = patch[2][R + _DR, R + _DC] # height gained (+) or lost (-) by the step
        dr, dc = env.goal[0] - env.pos[0], env.goal[1] - env.pos[1]
        align = np.cos(_ACTION_ANGLE - math.atan2(dc, -dr)) # angle toward the goal vs. each action's angle; 1 = straight at the goal
        x = np.stack([slope, rock, climb, align,
                      np.full(N_ACTIONS, vec[5]), np.full(N_ACTIONS, vec[4])], axis=1)
        return self.coder.active(x)


FEATURE_SETS = {"pos": PosTiles, "raw": RawTiles, "designed": DesignedTiles}


def make_features(kind, tiles_per_dim=4, n_tilings=8, size=2 ** 18, seed=0):
    return FEATURE_SETS[kind](tiles_per_dim, n_tilings, size, seed)
