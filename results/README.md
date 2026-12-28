# Results

The folders follow the order of the experiments.

| Folder | Contents | Seeds |
|---|---|---|
| `phase2/` | Weight tuning for the rule-based policy, FIFO and EDF baselines, effect of aging | 1500–1509 |
| `phase3/` | Decision trees, their accuracy and feature importance | training 1000–1099, validation 1500–1509 |
| `phase4/` | Tuning of the ML-assisted policy | 1500–1509 |
| `phase4/test/` | Final comparison of the four policies | 2000–2019 |
| `phase4/test_shifted_link/` | Same comparison with a worse link than the one used in training | 2000–2019 |
| `phase5/` | 6 to 24 agents, and the check with new seeds | see [phase5](phase5) |
| `critical_misses.csv` | Critical misses that no queue order can prevent | 4500–4531, 7000–7031 |
| `demo_trace_seed1_load0.8.json` | One example scenario | 1 |
