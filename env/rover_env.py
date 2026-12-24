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
    def reset(self, seed=None, options=None):
        """Reset the environment and return the initial observation and info. Also starts new episode and picks start/goal positions if not provided in options.
        Returns (obs, info):
            obs (dict): initial observation
            info (dict): initial info"""
        super().reset(seed=seed)
        options = options or {}
        n = self.size

        start = options.get("start")
        goal = options.get("goal")
        if start is None: # start near the top-left, goal near the bottom-right
            start = tuple(int(x) for x in self.np_random.integers(2, n // 4, size=2))
        if goal is None:
            goal = tuple(int(x) for x in self.np_random.integers(3 * n // 4, n - 2, size=2))

        if "terrain" in options: # inject a hand-made terrain (handy for tests)
            self.terrain = options["terrain"]
        else:
            self.terrain = generate_terrain(
                self.np_random, size=n, cell_size=self.cell_size,
                height_range=self.height_range, rock_density=self.rock_density,
                start=start, goal=goal)

        # Pad once so the egocentric window never indexes out of bounds.
        # Outside the map: max slope, rock = True ("wall"), height = nearest edge.
        p, t = self.radius, self.terrain
        self._pad_slope = np.pad(t.slope, p, constant_values=self._max_slope_deg)
        self._pad_rock = np.pad(t.rocks, p, constant_values=True)
        self._pad_height = np.pad(t.height, p, mode="edge")

        self.pos = start
        self.goal = goal
        if self.random_heading:
            self.heading = int(self.np_random.integers(8))
        else:
            self.heading = self._heading_towards_goal()
        self.battery = float(self.battery_capacity)
        self.steps = 0
        self.path = [self.pos]
        self.stats = dict(energy_used=0.0, blocked=0, unsafe_steps=0, slips=0)
        return self._obs(), self._info()

    # ------------------------------------------------------------------- step
    def step(self, action):
        """Take an action: turn with turn_cost or move with _try_move and base_cost + uphill_cost. 
        Returns (obs, reward, terminated, truncated, info):
            obs (dict): observation after the step
            reward (float): reward for this step
            terminated (bool): True if the episode has ended (goal reached or battery depleted)
            truncated (bool): True if the episode was truncated due to max_steps
            info (dict): additional information"""
        action = int(action)
        self.steps += 1
        energy, blocked, unsafe, slipped = 0.0, False, False, False
        move = None

        if self.action_mode == "turn":
            if action == FORWARD:
                move = DIRS[self.heading]
            elif action == TURN_LEFT:
                self.heading = (self.heading - 1) % 8
                energy = self.turn_cost
            else:
                self.heading = (self.heading + 1) % 8
                energy = self.turn_cost
        else:
            self.heading = action
            move = DIRS[action]

        if move is not None:
            energy, blocked, unsafe, slipped = self._try_move(move)

        self.battery -= energy
        self.stats["energy_used"] += energy
        self.stats["blocked"] += blocked
        self.stats["unsafe_steps"] += unsafe
        self.stats["slips"] += slipped

        reached = self._dist_cells() <= self.goal_tolerance
        depleted = self.battery <= 0.0 and not reached
        terminated = bool(reached or depleted)
        truncated = bool(not terminated and self.steps >= self.max_steps)

        reward = (-self.step_penalty
                  - self.energy_weight * energy
                  - self.collision_penalty * blocked
                  - self.unsafe_penalty * unsafe
                  + (self.goal_bonus if reached else 0.0)
                  - (self.depletion_penalty if depleted else 0.0))

        info = self._info()
        info.update(success=bool(reached), depleted=bool(depleted))
        return self._obs(), float(reward), terminated, truncated, info

    # -------------------------------------------------------------- dynamics
    def _try_move(self, move):
        """Attempt to move one cell. Blocked move with base_cost x distance. 
        Otherwise, energy = base_cost x distance + uphill_cost x height gain. Slipping is possible on steep slopes. Update self.pos and self.path if move succeeds.
        Returns (energy, blocked, unsafe, slipped):
            energy (float): energy spent on this move
            blocked (bool): True if move was blocked by rock or map edge
            unsafe (bool): True if move ended on a cell with slope > unsafe_slope_deg
            slipped (bool): True if move was blocked by slipping on a steep slope"""
        r, c = self.pos
        nr, nc = r + int(move[0]), c + int(move[1])
        step_len = math.hypot(*move) * self.cell_size

        in_bounds = 0 <= nr < self.size and 0 <= nc < self.size
        if not in_bounds or self.terrain.rocks[nr, nc]:
            # Bumped into a rock or the map edge: stay put, waste some energy.
            return self.base_cost * step_len, True, False, False

        rise = self.terrain.height[nr, nc] - self.terrain.height[r, c]
        energy = self.base_cost * step_len + self.uphill_cost * max(rise, 0.0)
        dest_slope = self.terrain.slope[nr, nc]

        if (self.slip_prob > 0 and dest_slope > self.slip_slope_deg
                and self.np_random.random() < self.slip_prob):
            return energy, False, False, True      # slid back: energy spent, no progress

        self.pos = (nr, nc)
        self.path.append(self.pos)
        return energy, False, bool(dest_slope > self.unsafe_slope_deg), False

    # ----------------------------------------------------------- observation
    def _goal_vector(self):
        """
        Computes offset from rover to goal
        Returns (dr, dc, dist):
            dr (int): row offset to goal
            dc (int): column offset to goal
            dist (float): Euclidean distance to goal
        """
        dr, dc = self.goal[0] - self.pos[0], self.goal[1] - self.pos[1]
        return dr, dc, math.hypot(dr, dc)

    def _heading_towards_goal(self):
        """
        Finds the compass heading (0-7) that points towards the goal from the current position.
        Returns (int): compass heading index (0 = north, 1 = northeast, ...)
        """
        dr, dc, _ = self._goal_vector()
        goal_angle = math.atan2(dc, -dr) # 0 = north, clockwise positive
        return int(round(goal_angle / (math.pi / 4))) % 8

    def _dist_cells(self):
        """
        Computes the Manhattan distance in cells from the current position to the goal.
        Returns (int): The Manhattan distance.
        """
        return max(abs(self.goal[0] - self.pos[0]), abs(self.goal[1] - self.pos[1]))

    def _obs(self):
        """
        Builds the observation dictionary containing the rover's state vector and the egocentric patch of terrain around it.
        Returns (dict): observation with keys "vector" and "patch"
        """
        r, c = self.pos
        dr, dc, dist = self._goal_vector()
        heading_angle = self.heading * math.pi / 4
        rel_bearing = _wrap(math.atan2(dc, -dr) - heading_angle)
        vector = np.array([
            r / (self.size - 1), c / (self.size - 1),           # position in [0, 1]
            math.sin(heading_angle), math.cos(heading_angle),
            max(self.battery, 0.0) / self.battery_capacity,     # battery fraction
            dist / self._max_dist,                              # goal distance
            math.sin(rel_bearing), math.cos(rel_bearing),       # goal direction
        ], dtype=np.float32)

        # Padded array index (r, c) is the window's top-left corner.
        w = self.window
        sl = (slice(r, r + w), slice(c, c + w))
        slope = np.clip(self._pad_slope[sl] / self._max_slope_deg, 0, 1)
        rocks = self._pad_rock[sl].astype(np.float32)
        rel_h = np.clip((self._pad_height[sl] - self.terrain.height[r, c])
                        / self._rel_height_scale, -1, 1)
        patch = np.stack([slope, rocks, rel_h]).astype(np.float32)
        return {"vector": vector, "patch": patch}

    def _info(self):
        """
        Collects and returns additional information about the rover's state, including position, goal, battery level, heading, distance to goal, and statistics.
        Returns (dict): info dictionary with keys "pos", "goal", "battery", "
        """
        return dict(pos=self.pos, goal=self.goal, battery=self.battery,
                    heading=self.heading, goal_distance=self._goal_vector()[2],
                    **self.stats)

    # ---------------------------------------------------------------- render
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        from env.render import render_rgb
        return render_rgb(self)
