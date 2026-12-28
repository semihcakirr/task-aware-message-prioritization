# Task-Aware Message Prioritization for Mobile AI Agents

Several AI agents share one gateway and send their messages over a mobile link whose speed keeps changing. This project looks at one question: in which order should the gateway send the waiting messages so that fewer of them miss their deadlines?

I built a simulator in Python and compared four scheduling policies on the same messages and the same link conditions. It was my term project for CSE 476 Mobile Communication Networks at Gebze Technical University.

![Architecture](docs/architecture.png)

## Policies

| Policy | Which message goes next |
|---|---|
| FIFO | The one that arrived first |
| EDF | The one with the earliest deadline |
| Rule-based | Highest score from criticality, remaining time and waiting time |
| ML-assisted | The rule-based score plus the deadline-miss risk predicted by a decision tree |

The scheduler works at the application layer. It only changes the order in which messages leave the gateway. TCP/IP and the radio side stay as they are.

## Results

Deadline-miss rate and goodput when the traffic is 90% of the link capacity, averaged over 20 test scenarios:

| Policy | Critical messages missed | Low-priority messages missed | Goodput (Mbit/s) | Longest low-priority wait (s) |
|---|---:|---:|---:|---:|
| FIFO | 79.4% | 39.5% | 2.03 | 24.7 |
| EDF | 43.2% | 44.7% | 2.08 | 28.9 |
| Rule-based | 13.3% | 23.0% | 3.02 | 37.1 |
| ML-assisted | 13.7% | 19.6% | 3.13 | 44.1 |

- Most of the gain comes from using task information. Both task-aware policies protect critical messages far better than FIFO and EDF.
- The decision tree did not reduce critical misses further. It helped low-priority traffic.
- In a separate check with 32 new seeds, the weighted miss rate fell from 12.37% with the tuned rule to 11.70% with the ML-assisted policy.
- There is a cost: some low-priority messages wait longer.

![Comparison of the four policies](results/phase4/test/fig_four_policies.png)

The full write-up is in [docs/report.pdf](docs/report.pdf). You can also open [demo/index.html](demo/index.html) in a browser to watch the policies work on an example.

## Run it

Python 3.12 or newer is needed.

```sh
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m pytest -q              # tests

export PYTHONPATH=src            # Windows PowerShell: $env:PYTHONPATH = "src"
python -m taskq.demo --seed 1 --load 0.8
```

The commands for repeating the experiments are in [src/README.md](src/README.md).

## Folders

| Folder | Contents |
|---|---|
| `src/taskq/` | Simulator, policies, decision tree and experiment code |
| `tests/` | Unit tests |
| `results/` | Result tables, figures and trained models |
| `demo/` | Browser demo |
| `docs/` | Report and architecture figure |

## Limits

The messages and the link are simulated, not recorded from a real network. The results show how the policies behave under these assumptions. They do not prove the same gain on real mobile traffic.
