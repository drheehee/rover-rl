"""Tabular Q-learning and Sarsa (Sutton & Barto, ch. 6).

Both keep a table Q[s, a]: "how much total reward do I expect if I am in state s,
take action a, and keep playing well afterwards?" After every step they nudge
that number toward a better guess (a TD update):

    Q(S, A)  <-  Q(S, A) + alpha * [ target - Q(S, A) ]

    alpha  = step size: how far to move toward the new guess (0 = never learn, 1 = overwrite)
    target = R + gamma * (value of the next state)      or just R if the episode ended
    gamma  = discount: how much future reward counts compared to reward right now

The ONLY difference between the two algorithms is how "value of the next state" is guessed:

    Sarsa       (on-policy):   Q(S', A')          the action A' we will really take next,
                                                  exploring mistakes included
    Q-learning  (off-policy):  max_a Q(S', a)     the best action, even if we are about to
                                                  explore something else instead
"""
import numpy as np


class TabularAgent:
    name = "tabular"

    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.99, epsilon=0.1, seed=0):
        self.n_actions = n_actions
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros((n_states, n_actions)) # start with every guess at 0

    def greedy_action(self, s):
        """Action with the largest Q(s, .). Ties are broken at random, otherwise an
        untrained table (all zeros) would always pick action 0.
        Returns (int): action index corresponding to the chosen neighbour."""
        q = self.Q[s]
        return int(self.rng.choice(np.flatnonzero(q == q.max())))

    def act(self, s, greedy=False):
        """epsilon-greedy: with probability epsilon explore, otherwise exploit.
        Returns (int): action index corresponding to the chosen neighbour."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.greedy_action(s)

    def next_state_value(self, s_next, a_next):
        raise NotImplementedError

    def update(self, s, a, r, s_next, a_next, terminated):
        """One TD update. `terminated` means the episode really ended (goal reached or
        battery dead), so there is no future to bootstrap from. A time-limit cut-off is
        NOT termination: the future still exists, so we keep bootstrapping.
        Returns (float): the TD error, which is how far we moved Q[s, a] toward the new guess."""
        target = r if terminated else r + self.gamma * self.next_state_value(s_next, a_next)
        td_error = target - self.Q[s, a]
        self.Q[s, a] += self.alpha * td_error
        return td_error


class SarsaAgent(TabularAgent):
    name = "Sarsa"

    def next_state_value(self, s_next, a_next):
        return self.Q[s_next, a_next] # the action we will actually take


class QLearningAgent(TabularAgent):
    name = "Q-learning"

    def next_state_value(self, s_next, a_next):
        return self.Q[s_next].max() # the best action, whatever we do next
