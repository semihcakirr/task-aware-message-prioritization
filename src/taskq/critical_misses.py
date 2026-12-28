from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .phase5 import PARAMS, ROOT, SCENARIOS, make_trace
from .policies import RuleBased
from .simulator import simulate

# How many critical misses under the tuned rule could no reordering of the queue prevent?
OUT = ROOT / "results/critical_misses.csv"
SEED_SETS = {"confirmation": range(4500, 4532), "additional": range(7000, 7032)}


def evaluate(args):
    name, seed, n, profile = args
    trace = make_trace(seed, n, profile)
    records = simulate(trace, RuleBased(**{**PARAMS, "w_aging": 0.05})).records
    tx = np.array(sorted((r.tx_start, r.tx_end) for r in records))
    late = blocked = 0
    for r in records:
        if r.criticality != 2 or not r.missed:
            continue
        late += 1
        # Earliest possible start: when the transmission in progress at arrival ends.
        i = np.searchsorted(tx[:, 0], r.created_at) - 1
        free = max(r.created_at, tx[i, 1]) if i >= 0 else r.created_at
        blocked += trace.link.finish_time(free, 8 * r.payload_bytes) + trace.prop_delay_s > r.deadline_at
    return dict(seed_set=name, seed=seed, n_agents=n, profile=profile, late=late, blocked=int(blocked))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    workers = ap.parse_args().workers
    tasks = [(k, s, n, p) for k, seeds in SEED_SETS.items() for s in seeds for n, p in SCENARIOS]
    with ProcessPoolExecutor(workers) as pool:
        df = pd.DataFrame(pool.map(evaluate, tasks))
    df.to_csv(OUT, index=False)
    total = df.groupby("seed_set")[["late", "blocked"]].sum()
    total["share"] = total.blocked / total.late
    print(total)


if __name__ == "__main__":
    main()
