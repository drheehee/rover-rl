# Baseline results

- Maps: 100 held-out, seeds 10000 to 10099
- Actions: `move8`, default energy model and rock density

| Agent  | Success | Steps | Path (m) | Energy | Energy vs A* | Collisions | Unsafe steps |
| ------ | ------: | ----: | -------: | -----: | -----------: | ---------: | -----------: |
| Random |      0% |     — |        — |      — |            — |      14.72 |        12.90 |
| Greedy |    100% |  48.7 |     66.8 |   79.0 |        1.03× |       0.00 |         2.97 |
| A*     |    100% |  50.8 |     67.2 |   76.6 |        1.00× |       0.00 |         0.08 |

Columns

- Success: share of maps where the rover reached the goal
- Steps, Path, Energy: averages over successful episodes only
- Energy vs A*: mean per-map energy ratio on maps both agents solved (lower is better, 1.00x is A*)
- Collisions, Unsafe steps:** averages per episode, over all episodes

Reproduce with `python -m experiments.eval_baselines`.
