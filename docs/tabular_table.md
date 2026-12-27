# Tabular control results

- Map: 12x12, map seed 5, height range 6.0 m, rock density 0.1, `move8` actions
- Runs: 5 seeds per algorithm, 2000 episodes each
- Learning: alpha=0.1, gamma=0.99, epsilon=0.1 (constant)

| Algo       | Greedy success | Greedy energy | Train unsafe / ep | Train return | Eps to 90% |
| ---------- | -------------: | ------------: | ----------------: | -----------: | ---------: |
| Sarsa      |           100% |          23.9 |              4.57 |         91.2 |        130 |
| Q-learning |           100% |          24.6 |              3.39 |         92.2 |        135 |

Columns

- Greedy success, Greedy energy: the final learned policy with no exploration, averaged over seeds
- Train unsafe / ep, Train return: averages over the last 200 training episodes (epsilon-greedy)
- Eps to 90%: first episode where the 50-episode moving average of success reaches 90%

A* reference on this map: energy 23.2, return 95.4, 1 unsafe step(s).

Reproduce with `python -m experiments.train_tabular`.
