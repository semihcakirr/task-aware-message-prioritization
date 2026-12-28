"""Decision-tree deadline-miss risk model: data collection, training, evaluation.

What the model predicts:
    P( this queued message will miss its deadline
       | decision-time features, the system keeps being scheduled by the
         REFERENCE policy )
It is NOT the causal probability of missing if the message were sent right
now. The reference policy is a parameter ("rule" = tuned rule-based,
"fifo" = FIFO). Deploying the model inside a different policy causes a
distribution shift; this is a known limitation and is measured in phase 4.

Data:
- At every scheduling decision of the reference policy, up to
  ``per_decision`` queued candidates are sampled at random (a separate RNG,
  so sampling never changes the trace) and their decision-time features
  (``features.candidate_features``) are recorded.
- Label y = 1 if that message is finally received after its deadline.
- TRAIN_SEEDS -> training (+ 5-fold cross-validation GROUPED BY SEED, so
  samples of one scenario never sit in both a training and a validation
  fold). VAL_SEEDS -> held-out evaluation. TEST_SEEDS are not touched.

Usage: python -m taskq.ml train --reference rule
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, brier_score_loss, log_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeClassifier, export_text

from .experiments import RESULTS, load_rule_params
from .features import FEATURE_NAMES, candidate_features
from .policies import FIFO, RuleBased
from .simulator import simulate
from .splits import LOADS, TRAIN_SEEDS, VAL_SEEDS
from .workload import ScenarioConfig, generate_trace

OUT = RESULTS / "phase3"


def reference_policy(name: str, trace):
    if name == "fifo":
        return FIFO()
    if name == "rule":
        return RuleBased(prop_delay_s=trace.prop_delay_s, **load_rule_params())
    raise ValueError(name)


def collect(seed: int, load: float, reference: str, per_decision: int = 3) -> pd.DataFrame:
    trace = generate_trace(ScenarioConfig(seed=seed, load=load))
    rng = np.random.default_rng([seed, int(round(load * 100)), 7])  # sampling only
    rows, ids, times = [], [], []

    def observe(queue, state):
        k = min(per_decision, len(queue))
        pick = rng.choice(len(queue), size=k, replace=False)
        X = candidate_features(queue, state, trace.prop_delay_s)[pick]
        rows.append(X)
        ids.extend(queue[i].message_id for i in pick)
        times.extend([state.now] * k)

    res = simulate(trace, reference_policy(reference, trace), on_decision=observe)
    missed = {r.message_id: r.missed for r in res.records}
    df = pd.DataFrame(np.vstack(rows), columns=FEATURE_NAMES)
    df["message_id"] = ids
    df["decision_time"] = times
    df["y"] = [int(missed[i]) for i in ids]
    df["seed"], df["load"] = seed, load
    return df


def build(seeds, reference: str) -> pd.DataFrame:
    return pd.concat([collect(s, l, reference) for l in LOADS for s in seeds], ignore_index=True)


def evaluate(model, df: pd.DataFrame) -> dict:
    X, y = df[list(FEATURE_NAMES)].to_numpy(), df["y"].to_numpy()
    p = model.predict_proba(X)[:, 1]
    yhat = (p >= 0.5).astype(int)
    prevalence = y.mean()
    out = {
        "n_samples": int(len(y)),
        "positive_rate": float(prevalence),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "accuracy@0.5": float(accuracy_score(y, yhat)),
        "precision@0.5": float(precision_score(y, yhat, zero_division=0)),
        "recall@0.5": float(recall_score(y, yhat, zero_division=0)),
        # simple non-learned references the tree must beat to be worth using
        "brier_constant_prevalence": float(brier_score_loss(y, np.full(len(y), prevalence))),
        "roc_auc_slack_heuristic": float(roc_auc_score(y, -df["est_slack_s"])),
        "accuracy_slack_rule(slack<0 => miss)": float(accuracy_score(y, (df["est_slack_s"] < 0).astype(int))),
    }
    # The decisions that matter: candidates the gateway still believes can make it
    # (estimated slack >= 0). For them "slack < 0" says nothing; does the tree?
    sav = (df["est_slack_s"] >= 0).to_numpy()
    if sav.any() and len(np.unique(y[sav])) == 2:
        out["savable_subset"] = {
            "n_samples": int(sav.sum()),
            "positive_rate": float(y[sav].mean()),
            "roc_auc_tree": float(roc_auc_score(y[sav], p[sav])),
            "roc_auc_slack_heuristic": float(roc_auc_score(y[sav], -df["est_slack_s"].to_numpy()[sav])),
            "brier_tree": float(brier_score_loss(y[sav], p[sav])),
            "brier_constant_prevalence": float(brier_score_loss(y[sav], np.full(sav.sum(), y[sav].mean()))),
        }
    out["per_class_roc_auc"] = {
        str(c): (float(roc_auc_score(g["y"], model.predict_proba(g[list(FEATURE_NAMES)].to_numpy())[:, 1]))
                 if g["y"].nunique() == 2 else None)
        for c, g in df.groupby("criticality")
    }
    out["per_load_roc_auc"] = {
        str(l): float(roc_auc_score(g["y"], model.predict_proba(g[list(FEATURE_NAMES)].to_numpy())[:, 1]))
        for l, g in df.groupby("load")
    }
    return out


def calibration_table(model, df: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    p = model.predict_proba(df[list(FEATURE_NAMES)].to_numpy())[:, 1]
    b = np.minimum((p * bins).astype(int), bins - 1)
    t = pd.DataFrame({"bin": b, "p": p, "y": df["y"].to_numpy()})
    return t.groupby("bin").agg(n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean")).reset_index()


def train(reference: str) -> dict:
    t0 = time.time()
    out = OUT / reference
    out.mkdir(parents=True, exist_ok=True)
    tr = build(TRAIN_SEEDS, reference)
    va = build(VAL_SEEDS, reference)
    assert not set(tr["seed"]) & set(va["seed"])

    search = GridSearchCV(
        DecisionTreeClassifier(random_state=0),
        {"max_depth": [3, 4, 5, 6, 8, 10], "min_samples_leaf": [20, 100, 500]},
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=5),
        n_jobs=-1,
    )
    search.fit(tr[list(FEATURE_NAMES)].to_numpy(), tr["y"].to_numpy(), groups=tr["seed"].to_numpy())
    model = search.best_estimator_  # refit on all TRAIN data by GridSearchCV

    metrics = {
        "reference_policy": reference,
        "best_params": search.best_params_,
        "cv_neg_log_loss": float(search.best_score_),
        "train": evaluate(model, tr),
        "validation": evaluate(model, va),
        "tree_depth": int(model.get_depth()),
        "tree_leaves": int(model.get_n_leaves()),
        "features": list(FEATURE_NAMES),
        "train_seeds": [min(TRAIN_SEEDS), max(TRAIN_SEEDS)],
        "val_seeds": [min(VAL_SEEDS), max(VAL_SEEDS)],
        "loads": list(LOADS),
        "sklearn_version": sklearn.__version__,
        "seconds": round(time.time() - t0, 1),
    }
    joblib.dump(model, out / "model.joblib")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]] \
        .sort_values("rank_test_score").to_csv(out / "cv_results.csv", index=False)
    pd.Series(model.feature_importances_, index=FEATURE_NAMES, name="importance") \
        .sort_values(ascending=False).to_csv(out / "feature_importance.csv")
    calibration_table(model, va).to_csv(out / "calibration_val.csv", index=False)
    (out / "tree_top_levels.txt").write_text(
        export_text(model, feature_names=list(FEATURE_NAMES), max_depth=3, decimals=2), encoding="utf-8")
    return metrics


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["train"])
    p.add_argument("--reference", choices=["rule", "fifo"], default="rule")
    a = p.parse_args(argv)
    m = train(a.reference)
    v = m["validation"]
    print(json.dumps({k: m[k] for k in ("reference_policy", "best_params", "tree_depth", "tree_leaves", "seconds")}))
    print(json.dumps({k: v[k] for k in v if not k.startswith("per_")}, indent=1))
    print("per class AUC:", v["per_class_roc_auc"], "per load AUC:", v["per_load_roc_auc"])
    print("savable subset (est. slack >= 0):", json.dumps(v.get("savable_subset"), indent=1))


if __name__ == "__main__":
    main()
