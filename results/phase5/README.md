# More agents and a check with new seeds

This step raises the number of agents and the traffic together, then repeats the comparison with 32 seeds that were not used before (4500–4531). It covers four traffic levels and two message profiles, 256 scenarios in total.

| Average of all scenarios | Tuned rule | ML-assisted |
|---|---:|---:|
| Weighted miss rate | 12.37% | 11.70% |
| Critical miss rate | 13.46% | 13.51% |
| Medium miss rate | 7.93% | 7.31% |
| Low-priority miss rate | 16.30% | 13.77% |
| Goodput (Mbit/s) | 2.54 | 2.62 |
| p95 delay (s) | 20.98 | 22.51 |

The weighted miss rate is `0.5 * high + 0.3 * medium + 0.2 * low`. The difference for critical messages is not statistically significant.

| Agents | Load | Tuned rule | ML-assisted |
|---:|---:|---:|---:|
| 6 | 0.3 | 8.46% | 8.31% |
| 12 | 0.6 | 9.94% | 9.80% |
| 18 | 0.9 | 13.94% | 13.13% |
| 24 | 1.2 | 17.13% | 15.57% |

I also tried a second decision tree that predicts whether sending a message now would save its deadline. It was better than the tuned rule but worse than the first tree, so the final scheduler keeps the first one.

The number of agents and the traffic grow together here, so these results do not show the effect of each one alone.
