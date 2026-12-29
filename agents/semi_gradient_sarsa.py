"""Episodic semi-gradient Sarsa with linear function approximation (Sutton & Barto, ch. 10).

Table Q[s, a] is replaced by q(s, a, w) = w . x(s, a), where x(s, a) is a binary
feature vector (see agents/features.py) and w is the weight vector we learn. Because the
features are binary, the gradient of q with respect to w is just x(s, a), so the update

    w  <-  w + alpha * [ R + gamma * q(S', A', w) - q(S, A, w) ] * x(S, A)

only touches the few weights that are switched on (one per tiling).

    semi-gradient:   the target R + gamma * q(S', A', w) also depends on w, but we treat it
                     as a fixed number and only differentiate q(S, A, w).
    alpha:           step size for the whole estimate; each of the n_tilings active weights 
                     moves by alpha / n_tilings, so the total change in q(S, A) is about 
                     alpha * TD error regardless of n_tilings.
"""
import numpy as np


class SemiGradientSarsa:
    name = "Semi-gradient Sarsa"

    def __init__(self, n_features, n_tilings, n_actions=8, alpha=0.2, gamma=0.99,
                 epsilon=0.1, epsilon_end=None, decay_episodes=1, seed=0):
        self.w = np.zeros(n_features)
        self.n_actions = n_actions
        self.alpha_per_weight = alpha / n_tilings
        self.gamma = gamma
        self.eps_start = epsilon
        self.eps_end = epsilon if epsilon_end is None else epsilon_end
        self.decay_episodes = max(1, decay_episodes)
        self.epsilon = epsilon
        self.rng = np.random.default_rng(seed)

    def set_episode(self, episode):
        """Linear epsilon schedule: eps_start -> eps_end over decay_episodes, then flat."""
        frac = min(episode / self.decay_episodes, 1.0)
        self.epsilon = self.eps_start + frac * (self.eps_end - self.eps_start)

    def q_values(self, idx):
        """q(S, .) for all actions, given the active weights idx of shape (n_actions, n_tilings).
        Returns: float array of shape (n_actions,)"""
        return self.w[idx].sum(axis=1) # (n_actions,)

    def act(self, idx, greedy=False):
        """epsilon-greedy: with probability epsilon explore, otherwise exploit.
        Returns (int): action index corresponding to the chosen neighbour."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q = self.q_values(idx)
        return int(self.rng.choice(np.flatnonzero(q == q.max()))) # random tie-break

    def update(self, idx_a, r, idx_next_a, terminated):
        """ 
        Args: 
            idx_a: active weights for (S, A)
            r: reward received after taking action A in state S
            idx_next_a: active weights for (S', A')
            terminated: bool, whether the episode ended after this step
        One TD update. `terminated` means the episode really ended (goal reached or battery dead, not time-limit cut-off).
        Returns (float): the TD error; how far we moved q(S, A) toward the new guess."""
        q = self.w[idx_a].sum()
        target = r if terminated else r + self.gamma * self.w[idx_next_a].sum()
        td_error = target - q
        np.add.at(self.w, idx_a, self.alpha_per_weight * td_error) # add.at: safe if a hash collides
        return td_error
