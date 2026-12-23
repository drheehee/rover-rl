"""RoverEnv: a Gymnasium environment for planetary rover navigation.

World:    2D grid. Each cell has a height, a slope (degrees) and a rock flag
          (see env/terrain.py).
State:    Dict observation
            "vector": [row, col, sin(heading), cos(heading), battery,
                       goal_distance, sin(goal_bearing), cos(goal_bearing)]
            "patch":  (3, W, W) egocentric window centred on the rover:
                       channel 0 = slope, 1 = rock, 2 = height relative to rover
Actions:  action_mode="turn"  -> 0 forward, 1 turn left, 2 turn right (45 deg)
          action_mode="move8" -> 0..7 move one cell in that compass direction
Dynamics: energy = base cost * step length + uphill cost * metres climbed,
          optional slip on steep cells, rocks and map edges block movement.
"""
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from env.terrain import Terrain, generate_terrain

# Compass directions as (d_row, d_col); index = heading. Row 0 is the top (north).
DIRS = np.array([(-1, 0), # N
                 (-1, 1), # NE
                 (0, 1), # E
                 (1, 1), # SE
                 (1, 0), # S
                 (1, -1), # SW
                 (0, -1), # W
                 (-1, -1)])  # NW

FORWARD, TURN_LEFT, TURN_RIGHT = 0, 1, 2


def _wrap(angle):
    """Wrap an angle to [-pi, pi]."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


