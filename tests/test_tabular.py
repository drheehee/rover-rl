import numpy as np
import pytest

from agents.tabular import QLearningAgent, SarsaAgent
from env.rover_env import RoverEnv
from env.terrain import Terrain


def agent(cls, **kw):
    kw = dict(alpha=0.5, gamma=0.5, epsilon=0.0) | kw
    return cls(n_states=4, n_actions=2, **kw)


def test_q_learning_update_uses_max_of_next_state():
    q = agent(QLearningAgent)
    q.Q[1] = [2.0, 5.0]
    td = q.update(s=0, a=0, r=1.0, s_next=1, a_next=0, terminated=False)
    # target = 1 + 0.5 * max(2, 5) = 3.5 ; Q = 0 + 0.5 * 3.5
    assert q.Q[0, 0] == pytest.approx(1.75) and td == pytest.approx(3.5)


def test_sarsa_update_uses_the_action_actually_taken_next():
    s = agent(SarsaAgent)
    s.Q[1] = [2.0, 5.0]
    s.update(s=0, a=0, r=1.0, s_next=1, a_next=0, terminated=False)
    # target = 1 + 0.5 * Q[1, 0] = 2.0 ; Q = 0 + 0.5 * 2.0
    assert s.Q[0, 0] == pytest.approx(1.0)


def test_terminal_transition_does_not_bootstrap():
    for cls in (QLearningAgent, SarsaAgent):
        a = agent(cls)
        a.Q[1] = [100.0, 100.0]
        a.update(s=0, a=0, r=1.0, s_next=1, a_next=0, terminated=True)
        assert a.Q[0, 0] == pytest.approx(0.5)          # alpha * r only


def test_greedy_action_breaks_ties_randomly():
    a = agent(QLearningAgent)                            # all zeros: every action ties
    picks = {a.greedy_action(0) for _ in range(50)}
    assert picks == {0, 1}


def test_greedy_action_picks_the_largest_q():
    a = agent(QLearningAgent)
    a.Q[2] = [0.1, 0.9]
    assert all(a.act(2) == 1 for _ in range(20))


def test_epsilon_one_always_explores():
    a = agent(QLearningAgent, epsilon=1.0)
    a.Q[2] = [0.0, 10.0]
    assert {a.act(2) for _ in range(100)} == {0, 1}


def test_same_seed_same_choices():
    x, y = agent(SarsaAgent, epsilon=0.5, seed=4), agent(SarsaAgent, epsilon=0.5, seed=4)
    assert [x.act(0) for _ in range(30)] == [y.act(0) for _ in range(30)]


@pytest.mark.parametrize("cls", [QLearningAgent, SarsaAgent])
def test_learns_to_reach_the_goal_on_a_small_flat_map(cls):
    n = 6
    terrain = Terrain(np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n), bool), 1.0)
    opts = dict(terrain=terrain, start=(0, 0), goal=(n - 1, n - 1))
    env = RoverEnv(size=n, action_mode="move8", max_steps=60)
    ag = cls(n * n, env.action_space.n, alpha=0.2, gamma=0.99, epsilon=0.1, seed=0)
    state = lambda: env.pos[0] * n + env.pos[1]

    for _ in range(400):
        env.reset(options=opts)
        s, a, done = state(), ag.act(state()), False
        while not done:
            _, r, term, trunc, _ = env.step(a)
            s2 = state(); a2 = ag.act(s2)
            ag.update(s, a, r, s2, a2, term)
            s, a, done = s2, a2, term or trunc

    env.reset(options=opts)
    done = False
    while not done:
        _, _, term, trunc, info = env.step(ag.act(state(), greedy=True))
        done = term or trunc
    assert info["success"] and env.steps <= 8            # near the 4-step optimum
