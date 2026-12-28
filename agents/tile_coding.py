"""Hashed tile coding (Sutton & Barto, section 9.5.4).

Chop the continuous input space into a grid of tiles. One grid is a "tiling".
Stack several tilings, each shifted a little, so a point falls in exactly one tile of
each tiling. The point's feature vector is binary and has exactly `n_tilings` ones.

    - few tiles / wide tiles  -> coarse, generalises a lot, cannot tell nearby points apart
    - many tiles / narrow     -> fine detail, but each tile is rarely visited, so slow to learn
    - more tilings            -> finer effective resolution (tile width / n_tilings) with the
                                 same generalisation width

With several input dimensions the number of tiles explodes (tiles ** dims), so tile
indices are hashed into a fixed-size weight vector. Two different tiles occasionally
share a slot (a collision), but hopefully this is rare.
"""
import numpy as np


class TileCoder:
    def __init__(self, lows, highs, tiles_per_dim, n_tilings, size=2 ** 18, seed=0):
        self.lows = np.asarray(lows, dtype=float)
        self.highs = np.asarray(highs, dtype=float)
        self.d = len(self.lows)
        self.tiles = tiles_per_dim
        self.n_tilings = n_tilings
        self.size = size
        # Tiling k is shifted by a fraction of a tile in each dimension. The shift
        # per dimension uses the odd numbers 1, 3, 5, ... (an "asymmetric displacement"),
        # which spreads the tilings out evenly instead of lining them up on a diagonal.
        k = np.arange(n_tilings)[:, None]
        i = np.arange(self.d)[None, :]
        self.offsets = ((k * (2 * i + 1)) % n_tilings) / n_tilings # (n_tilings, d)
        rng = np.random.default_rng(seed)
        self._primes = rng.integers(1, 2 ** 20, size=self.d + 2) # hash multipliers
        self._tiling_ids = np.arange(n_tilings)

    def active(self, x, extra=None):
        """Indices of the active tiles for points x of shape (..., d).

        Returns: int array of shape (..., n_tilings), each in [0, size).
        `extra` (optional, broadcastable to x.shape[:-1]) is an integer folded into the
        hash, e.g. the action id, so the same tile gets different weights per action."""
        x = np.asarray(x, dtype=float)
        unit = np.clip((x - self.lows) / (self.highs - self.lows), 0.0, 1.0)
        scaled = unit * self.tiles                                       # in tile widths
        coords = np.floor(scaled[..., None, :] + self.offsets).astype(np.int64)
        h = coords @ self._primes[:self.d] + self._tiling_ids * self._primes[self.d]
        if extra is not None:
            h = h + np.asarray(extra, dtype=np.int64)[..., None] * self._primes[self.d + 1]
        return h % self.size
