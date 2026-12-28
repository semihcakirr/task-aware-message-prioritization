"""Phase 4: tune the ML-assisted policy on VAL seeds, then the final TEST run.

Commands (PYTHONPATH=src):
    python -m taskq.phase4 tune-ml   # VAL seeds only
    python -m taskq.phase4 test      # TEST seeds: all four policies, once
    python -m taskq.phase4 shift     # TEST seeds under unseen (harsher) link conditions

Tuning budget: the ML policy starts from the tuned rule-based weights and
searches 48 settings (reference model x w_risk x w_urg x w_aging), fewer
than the 120 settings searched for rule-based, with the SAME objective and
the SAME validation seeds. w_risk = 0 is excluded on purpose: the ML policy
must actually use the model.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import stats

from .experiments import RESULTS, baseline_factories, load_rule_params, objective, run_grid
from .ml_policy import MLAssisted
from .splits import LOADS, TEST_SEEDS, VAL_SEEDS

OUT = RESULTS / "phase4"
GRID = {
    "reference": ["rule", "fifo"],
    "w_risk": [0.5, 1.0, 2.0, 4.0],
    "w_urg": [0.5, 1.0, 2.0],
    "w_aging": [0.1, 0.25],
}
# Unseen conditions for a robustness check (never used in training or tuning).
SHIFTED_LINK = {"p_outage_in_bad": 0.4, "bad_capacity_bps": (0.3e6, 1.5e6), "p_good_to_bad": 0.15}


def load_model(reference: str):
    return joblib.load(RESULTS / "phase3" / reference / "model.joblib")


def ml_factory(params: dict):
    model = load_model(params["reference"])
    weights = {k: v for k, v in params.items() if k != "reference"}
    return lambda tr: MLAssisted(model, prop_delay_s=tr.prop_delay_s, **weights)


def tune_ml() -> dict:
    rule = load_rule_params()
    combos = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    factories = {}
    for c in combos:
        params = {**rule, **c}
        factories[json.dumps(params, sort_keys=True)] = ml_factory(params)
    df = run_grid(factories, VAL_SEEDS, LOADS)
    scores = (df.groupby("policy").apply(objective, include_groups=False)
              .rename("objective").sort_values().reset_index())
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(OUT / "ml_tuning.csv", index=False)
    best = json.loads(scores.iloc[0]["policy"])
    rule_obj = json.loads((RESULTS / "phase2" / "rule_params.json").read_text())["objective"]
    (OUT / "ml_params.json").write_text(json.dumps({
        "params": best, "objective": float(scores.iloc[0]["objective"]),
        "rule_based_objective_same_seeds": rule_obj, "grid": GRID, "tuned_on": "VAL_SEEDS",
    }, indent=2), encoding="utf-8")
    return best


def all_four() -> dict:
    ml_params = json.loads((OUT / "ml_params.json").read_text())["params"]
    return {**baseline_factories(load_rule_params()), "ML-assisted": ml_factory(ml_params)}


def paired(df: pd.DataFrame, a: str, b: str, metrics: list[str]) -> pd.DataFrame:
    """Per load: mean of (a - b) over seeds, paired 95 % CI, Wilcoxon p-value."""
    rows = []
    for load, g in df.groupby("load"):
        pa = g[g.policy == a].set_index("seed")
        pb = g[g.policy == b].set_index("seed")
        for m in metrics:
            d = (pa[m] - pb[m]).dropna()
            n = len(d)
            half = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            try:
                p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            except ValueError:
                p = np.nan
            rows.append({"load": load, "comparison": f"{a} - {b}", "metric": m, "mean_diff": d.mean(),
                         "ci95_low": d.mean() - half, "ci95_high": d.mean() + half,
                         "wilcoxon_p": p,
                         "a_better_seeds": int((d > 0).sum() if m in HIGHER_IS_BETTER else (d < 0).sum()),
                         "n_seeds": n})
    return pd.DataFrame(rows)


HIGHER_IS_BETTER = {"goodput_mbps"}
PAIRED_METRICS = ["critical_miss_rate", "miss_rate_medium", "miss_rate_low", "goodput_mbps",
                  "p95_delay_s", "mean_delay_s", "max_wait_low_s"]


def run_test(tag: str, base_cfg: dict | None = None):
    df = run_grid(all_four(), TEST_SEEDS, LOADS, base_cfg)
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "test_metrics.csv", index=False)
    pr = pd.concat([paired(df, "ML-assisted", b, PAIRED_METRICS) for b in ("Rule-based", "EDF", "FIFO")])
    pr.to_csv(out / "paired_tests.csv", index=False)
    cols = ["critical_miss_rate", "miss_rate_medium", "miss_rate_low", "goodput_mbps",
            "p95_delay_s", "max_wait_low_s"]
    print(df.groupby(["load", "policy"])[cols].mean().round(3).to_string())
    print(pr[pr.comparison == "ML-assisted - Rule-based"].round(4).to_string(index=False))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["tune-ml", "test", "shift"])
    a = p.parse_args(argv)
    t0 = time.time()
    if a.command == "tune-ml":
        print("best ML-assisted params (VAL):", tune_ml())
        print(pd.read_csv(OUT / "ml_tuning.csv").head(8).to_string(index=False))
    elif a.command == "test":
        run_test("test")
    else:
        run_test("test_shifted_link", SHIFTED_LINK)
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
