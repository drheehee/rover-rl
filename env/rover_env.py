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
    """Wraps an angle to [-pi, pi]. 
    Used for goal bearing relative to heading, so that sin/cos is continuous."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


class RoverEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 4}

    def __init__(
        self,
        size=64,
        cell_size=1.0,
        height_range=10.0,
        rock_density=0.05,
        action_mode="turn",
        window_radius=3,

        # --- energy / dynamics ---
        battery_capacity=250.0,
        base_cost=1.0,        # energy per metre travelled on flat ground
        uphill_cost=2.0,      # extra energy per metre of height gained
        turn_cost=0.2,        # energy per 45-degree turn
        slip_prob=0.0,        # 0 disables slipping
        slip_slope_deg=25.0,  # slipping can happen when entering a cell steeper than this
        unsafe_slope_deg=30.0,

        # --- episode ---
        max_steps=500,
        goal_tolerance=1,     # reached when within this many cells (Chebyshev)
        random_heading=False,

        # --- rewards (version 1) ---
        goal_bonus=100.0,
        step_penalty=0.1,
        energy_weight=0.1,
        collision_penalty=1.0,
        unsafe_penalty=1.0,
        depletion_penalty=20.0,
        render_mode=None,
    ):
        assert action_mode in ("turn", "move8")
        self.size, self.cell_size, self.height_range = size, cell_size, height_range
        self.rock_density = rock_density
        self.action_mode = action_mode
        self.radius = window_radius
        self.window = 2 * window_radius + 1
        self.battery_capacity = battery_capacity
        self.base_cost, self.uphill_cost, self.turn_cost = base_cost, uphill_cost, turn_cost
        self.slip_prob, self.slip_slope_deg = slip_prob, slip_slope_deg
        self.unsafe_slope_deg = unsafe_slope_deg
        self.max_steps, self.goal_tolerance = max_steps, goal_tolerance
        self.random_heading = random_heading
        self.goal_bonus, self.step_penalty = goal_bonus, step_penalty
        self.energy_weight = energy_weight
        self.collision_penalty, self.unsafe_penalty = collision_penalty, unsafe_penalty
        self.depletion_penalty = depletion_penalty
        self.render_mode = render_mode

        self._max_dist = math.hypot(size, size)
        self._rel_height_scale = 2.0   # metres that map to +-1 in the patch
        self._max_slope_deg = 45.0     # slope that maps to 1.0 in the patch

        self.action_space = spaces.Discrete(3 if action_mode == "turn" else 8)
        self.observation_space = spaces.Dict({
            "vector": spaces.Box(-1.0, 1.0, shape=(8,), dtype=np.float32),
            "patch": spaces.Box(-1.0, 1.0, shape=(3, self.window, self.window),
                                dtype=np.float32),
        })

    # ------------------------------------------------------------------ reset
    