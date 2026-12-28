"""Fixed, disjoint seed sets so that tuning/training never sees test traces.

- TRAIN_SEEDS: generate labelled data for the decision tree (phase 3).
- VAL_SEEDS:   choose hyper-parameters / score weights (rule-based AND ML,
               with the same procedure, so the comparison is fair).
- TEST_SEEDS:  final reported results only; nothing is tuned on them.

Seeds 1-10 were used once, before this split existed, to sanity-check that
the default scenario is neither trivial nor hopeless (FIFO vs a throwaway
EDF only); the scenario was not changed afterwards. They are not reused.
"""

TRAIN_SEEDS = tuple(range(1000, 1100))
VAL_SEEDS = tuple(range(1500, 1510))
TEST_SEEDS = tuple(range(2000, 2020))

# Offered loads evaluated in the experiments.
LOADS = (0.3, 0.5, 0.7, 0.9)

assert not (set(TRAIN_SEEDS) & set(VAL_SEEDS) or set(TRAIN_SEEDS) & set(TEST_SEEDS)
            or set(VAL_SEEDS) & set(TEST_SEEDS))
