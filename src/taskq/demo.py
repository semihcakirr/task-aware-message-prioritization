"""Quick sanity run: generate one trace, simulate FIFO, print the metrics.

Usage (from the project root):
    python -m taskq.demo --seed 1 --load 0.8 --save-trace results/demo_trace.json
"""
from __future__ import annotations

import argparse
import math

from .metrics import summarize
from .policies import FIFO
from .simulator import simulate
from .workload import ScenarioConfig, generate_trace


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--load", type=float, default=0.8)
    p.add_argument("--duration", type=float, default=120.0)
    p.add_argument("--save-trace", default=None)
    a = p.parse_args(argv)

    trace = generate_trace(ScenarioConfig(seed=a.seed, load=a.load, duration_s=a.duration))
    if a.save_trace:
        trace.save_json(a.save_trace)
    res = simulate(trace, FIFO())
    s = summarize(res)

    caps = [c for _, c in trace.link.segments[:-1]]
    print(f"seed={a.seed} load={a.load} messages={len(trace.messages)} "
          f"nominal_capacity={trace.nominal_capacity_bps/1e6:.2f} Mbps "
          f"outage_slots={sum(c == 0 for c in caps)}/{len(caps)}")
    for k, v in s.items():
        print(f"  {k:24s} {v:.4f}" if isinstance(v, float) and not math.isnan(v) else f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
