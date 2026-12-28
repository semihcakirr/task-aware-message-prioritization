# Source code

| File | Contents |
|---|---|
| `models.py` | Messages, the time-varying link and a complete trace |
| `workload.py` | Generates messages and link conditions from a seed |
| `simulator.py` | Discrete-event simulation of the gateway and the link |
| `policies.py` | FIFO, EDF and rule-based policies |
| `features.py` | Features the gateway knows when it makes a decision |
| `ml.py` | Collects training data and trains the decision tree |
| `ml_policy.py` | ML-assisted policy |
| `metrics.py` | Miss rates, delay, throughput, goodput and waiting time |
| `splits.py` | Separate seeds for training, validation and testing |
| `experiments.py`, `phase4.py`, `phase5.py`, `phase5_confirm.py` | Experiments |
| `critical_misses.py` | Counts critical misses that no queue order can prevent |
| `plots.py` | Figures and summary tables |
| `demo.py` | A short run with one scenario |

## Rule-based score

`score = w_crit * criticality / 2 + w_urg * urgency + w_aging * wait / 10 s`

Urgency is `exp(-slack / tau)` while the message can still arrive on time, and 0 after that. The weights were chosen on validation seeds: `w_crit = 2`, `w_urg = 1`, `w_aging = 0.1`, `tau = 1 s`. The ML-assisted policy adds the risk predicted by the decision tree to this score.

## Repeat the experiments

Run these from the project root with `PYTHONPATH=src`:

```sh
# rule-based policy: tuning, baselines, effect of aging
python -m taskq.experiments tune-rule
python -m taskq.experiments baselines
python -m taskq.experiments aging-sweep
python -m taskq.plots phase2

# decision tree
python -m taskq.ml train --reference rule
python -m taskq.ml train --reference fifo
python -m taskq.plots phase3

# final comparison
python -m taskq.phase4 tune-ml
python -m taskq.phase4 test
python -m taskq.phase4 shift
python -m taskq.plots phase4

# more agents, then the check with new seeds
python -m taskq.phase5 all
python -m taskq.phase5_confirm
```

## Assumptions

- One complete message is sent at a time and is not interrupted.
- A message is on time if it is received before its deadline. Propagation delay is 0.02 s.
- The link switches between a good state (4 to 8 Mbit/s) and a bad state (0.5 to 2 Mbit/s), with occasional outages.
- 25% of the messages are high priority, 45% medium and 30% low.
