"""Experiment runner: policies x offered loads x seeds -> one tidy CSV row each.

Commands (from the project root, with PYTHONPATH=src):
    python -m taskq.experiments tune-rule   # grid search on VAL_SEEDS
    python -m taskq.experiments baselines   # FIFO / EDF / rule-based on VAL_SEEDS

Tuning objective (fixed BEFORE looking at results, and to be reused with the
same budget for the ML-assisted policy): mean over loads and seeds of

    J = 0.5 * miss_rate_high + 0.3 * miss_rate_medium + 0.2 * miss_rate_low

i.e. critical traffic matters most, but misses of ordinary traffic also
count, so a weight setting that simply starves low traffic is penalised.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from .metrics import summarize
from .policies import EDF, FIFO, RuleBased
from .simulator import simulate
from .splits import LOADS, VAL_SEEDS
from .workload import ScenarioConfig, generate_trace

RESULTS = Path(__file__).resolve().parents[2] / "results"
OBJECTIVE_WEIGHTS = {"miss_rate_high": 0.5, "miss_rate_medium": 0.3, "miss_rate_low": 0.2}


def objective(df: pd.DataFrame) -> float:
    return float(sum(w * df[c].mean() for c, w in OBJECTIVE_WEIGHTS.items()))


def run_grid(policy_factories: dict[str, Callable], seeds, loads, base_cfg: dict | None = None):
    """Each (seed, load) trace is generated ONCE and replayed for every policy."""
    rows = []
    for load in loads:
        for seed in seeds:
            trace = generate_trace(ScenarioConfig(seed=seed, load=load, **(base_cfg or {})))
            for label, make in policy_factories.items():
                s = summarize(simulate(trace, make(trace)))
                s.update(policy=label, load=load, seed=seed)
                rows.append(s)
    return pd.DataFrame(rows)


def load_rule_params(path: Path = RESULTS / "phase2" / "rule_params.json") -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["params"]


def tune_rule(out_dir: Path) -> dict:
    grid = {
        # first grid {0.5,1,2}^3 put the best point on the edge (w_crit=2,
        # w_aging=0.5), so the grid was extended once in that direction
        "w_crit": [0.5, 1.0, 2.0, 4.0],
        "w_urg": [0.5, 1.0, 2.0],
        "w_aging": [0.1, 0.25, 0.5, 1.0, 2.0],
        "urgency_scale_s": [0.5, 1.0],
    }
    combos = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    factories = {
        json.dumps(p, sort_keys=True): (lambda tr, p=p: RuleBased(prop_delay_s=tr.prop_delay_s, **p))
        for p in combos
    }
    df = run_grid(factories, VAL_SEEDS, LOADS)
    scores = (
        df.groupby("policy")
        .apply(objective, include_groups=False)
        .rename("objective")
        .sort_values()
        .reset_index()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    scores.to_csv(out_dir / "rule_tuning.csv", index=False)
    best = json.loads(scores.iloc[0]["policy"])
    (out_dir / "rule_params.json").write_text(
        json.dumps(
            {"params": best, "objective": float(scores.iloc[0]["objective"]),
             "objective_weights": OBJECTIVE_WEIGHTS, "tuned_on": "VAL_SEEDS",
             "seeds": list(VAL_SEEDS), "loads": list(LOADS), "grid": grid},
            indent=2,
        ),
        encoding="utf-8",
    )
    return best


def baseline_factories(rule_params: dict) -> dict[str, Callable]:
    return {
        "FIFO": lambda tr: FIFO(),
        "EDF": lambda tr: EDF(),
        "Rule-based": lambda tr: RuleBased(prop_delay_s=tr.prop_delay_s, **rule_params),
    }


AGING_WEIGHTS = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)


def aging_sweep(rule_params: dict) -> pd.DataFrame:
    """Vary only w_aging (others at tuned values) to expose the starvation trade-off."""
    factories = {
        f"{w}": (lambda tr, w=w: RuleBased(prop_delay_s=tr.prop_delay_s, **{**rule_params, "w_aging": w}))
        for w in AGING_WEIGHTS
    }
    df = run_grid(factories, VAL_SEEDS, LOADS)
    df["w_aging"] = df["policy"].astype(float)
    return df


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tune-rule", "baselines", "aging-sweep"])
    a = p.parse_args(argv)
    out = RESULTS / "phase2"
    t0 = time.time()
    if a.command == "tune-rule":
        best = tune_rule(out)
        print("best rule-based params (VAL seeds):", best)
    elif a.command == "aging-sweep":
        df = aging_sweep(load_rule_params())
        df.to_csv(out / "aging_sweep_val.csv", index=False)
        cols = ["critical_miss_rate", "miss_rate_low", "max_wait_low_s", "p95_delay_low_s"]
        print(df.groupby(["load", "w_aging"])[cols].mean().round(3).to_string())
    else:
        df = run_grid(baseline_factories(load_rule_params()), VAL_SEEDS, LOADS)
        out.mkdir(parents=True, exist_ok=True)
        df.to_csv(out / "baselines_val.csv", index=False)
        cols = ["critical_miss_rate", "miss_rate_medium", "miss_rate_low",
                "mean_delay_s", "p95_delay_s", "throughput_mbps", "goodput_mbps", "max_wait_low_s"]
        print(df.groupby(["load", "policy"])[cols].mean().round(3).to_string())
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
