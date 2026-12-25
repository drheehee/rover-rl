"""Baseline 1: uniformly random actions. The floor every method must beat."""
import numpy as np

class RandomAgent:
    name = "Random"

    def __init__(self, seed=0):
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, env, seed=None):
        if seed is not None: # reseed per episode for reproducibility
            self.rng = np.random.default_rng(seed)

    def act(self, obs, env):
        return int(self.rng.integers(env.action_space.n))
