"""Baseline 2: A* on the full known map (near-optimal reference).

The edge cost mirrors the environment's energy model, so the cheapest path is
the one that uses the least battery:
    cost(step) = base_cost * length + uphill_cost * metres climbed
                 + unsafe_cost  (if the destination is steeper than unsafe_slope_deg)
Rocks are impassable. A* uses privileged information (the whole terrain), which
is why it is a reference point rather than a fair competitor for the RL agents.
"""
import heapq
import math

from env.rover_env import DIRS

_DIR_TO_ACTION = {(int(dr), int(dc)): a for a, (dr, dc) in enumerate(DIRS)}


def plan(terrain, start, goal, base_cost=1.0, uphill_cost=2.0, cell_size=1.0,
         unsafe_slope_deg=30.0, unsafe_cost=5.0, tolerance=1):
    """Run A* search over 8-neighbour grid. Cost: base_cost × length + uphill_cost × metres climbed + unsafe_cost
    Returns: 
        (path, cost): a list of (row, col) cells from start to any cell within `tolerance` (Chebyshev) of goal and total cost."""
    n_rows, n_cols = terrain.height.shape

    def cheb(p): # Chebyshev distance to goal (max of row and col differences)
        return max(abs(p[0] - goal[0]), abs(p[1] - goal[1]))

    def heuristic(p): # every step costs at least base_cost * cell_size -> admissible
        return base_cost * cell_size * max(0, cheb(p) - tolerance)

    frontier = [(heuristic(start), 0.0, start)]
    best_g, parent, closed = {start: 0.0}, {}, set()

    while frontier:
        _, g, cur = heapq.heappop(frontier)
        if cur in closed:
            continue
        closed.add(cur)
        if cheb(cur) <= tolerance:
            path = [cur]
            while path[-1] in parent:
                path.append(parent[path[-1]])
            return path[::-1], g
        r, c = cur
        for dr, dc in DIRS:
            nr, nc = r + int(dr), c + int(dc)
            if not (0 <= nr < n_rows and 0 <= nc < n_cols) or terrain.rocks[nr, nc]:
                continue
            nxt = (nr, nc)
            if nxt in closed:
                continue
            rise = terrain.height[nr, nc] - terrain.height[r, c]
            step = (base_cost * math.hypot(dr, dc) * cell_size
                    + uphill_cost * max(rise, 0.0)
                    + (unsafe_cost if terrain.slope[nr, nc] > unsafe_slope_deg else 0.0))
            ng = g + step
            if ng < best_g.get(nxt, math.inf):
                best_g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(frontier, (ng + heuristic(nxt), ng, nxt))
    return None, math.inf


class AStarAgent:
    """Plans once, follows the path, and replans if the rover ends up off-plan
    (for example after a slip). Works in action_mode="move8"."""
    name = "A*"

    def __init__(self, unsafe_cost=5.0):
        self.unsafe_cost = unsafe_cost
        self.path, self.idx = None, 0

    def reset(self, env, seed=None):
        if env.action_mode != "move8":
            raise ValueError("AStarAgent needs action_mode='move8'")
        self.path, self.idx = None, 0

    def _replan(self, env):
        """
        Calls plan() to compute a new path from the current position to the goal.
        """
        self.path, _ = plan(env.terrain, env.pos, env.goal,
                            base_cost=env.base_cost, uphill_cost=env.uphill_cost,
                            cell_size=env.cell_size, unsafe_slope_deg=env.unsafe_slope_deg,
                            unsafe_cost=self.unsafe_cost, tolerance=env.goal_tolerance)
        self.idx = 0

    def act(self, obs, env):
        """
        Action selection: if the rover is off the planned path, replan. Then follow the path.
        Returns: action index corresponding to the next step in the path.
        If no path is found (unsolvable map), returns 0 (stand still).
        """
        if self.path is None or env.pos != self.path[self.idx]:
            self._replan(env)
        if self.path is None or len(self.path) < 2 or self.idx + 1 >= len(self.path):
            return 0                       # no path (unsolvable map): just stand still-ish
        cur, nxt = self.path[self.idx], self.path[self.idx + 1]
        self.idx += 1
        return _DIR_TO_ACTION[(nxt[0] - cur[0], nxt[1] - cur[1])]
