"""Phase 4 tests: ML-assisted policy correctness."""
import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from taskq import ml
from taskq.features import FEATURE_NAMES
from taskq.ml_policy import FastTree, MLAssisted
from taskq.models import HIGH, LOW, MEDIUM, Message
from taskq.policies import GatewayState, RuleBased
from taskq.simulator import simulate
from taskq.workload import ScenarioConfig, generate_trace


@pytest.fixture(scope="module")
def small_model():
    df = ml.collect(seed=1003, load=0.9, reference="fifo", per_decision=3)
    X, y = df[list(FEATURE_NAMES)].to_numpy(), df["y"].to_numpy()
    return DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=0).fit(X, y), X


def test_fast_tree_matches_sklearn(small_model):
    model, X = small_model
    rng = np.random.default_rng(0)
    noisy = X * rng.uniform(0.5, 1.5, size=X.shape)  # also points off the training data
    for data in (X, noisy):
        np.testing.assert_allclose(FastTree(model).risk(data), model.predict_proba(data)[:, 1])


def test_zero_risk_weight_equals_rule_based(small_model):
    model, _ = small_model
    w = dict(w_crit=2.0, w_urg=1.0, w_aging=0.1, urgency_scale_s=1.0)
    trace = generate_trace(ScenarioConfig(seed=2003, load=0.9, duration_s=60))
    rb = simulate(trace, RuleBased(prop_delay_s=trace.prop_delay_s, **w))
    mla = simulate(trace, MLAssisted(model, w_risk=0.0, prop_delay_s=trace.prop_delay_s, **w))
    order = lambda res: [r.message_id for r in sorted(res.records, key=lambda r: r.tx_start)]
    assert order(rb) == order(mla)


def test_hopeless_message_gets_no_risk_boost(small_model):
    model, _ = small_model
    pol = MLAssisted(model, w_crit=0, w_urg=0, w_aging=0, w_risk=1.0)
    q = [Message(0, "T0", 0, HIGH, 0.0, 0.001, 50_000),   # already cannot make it
         Message(1, "T1", 0, LOW, 0.0, 20.0, 1_000)]
    s = pol.scores(q, GatewayState(0.0, 2, 51_000, 1e6))
    assert s[0] == 0.0 and s[1] >= 0.0


def test_ml_policy_tie_break_and_no_mutation(small_model):
    model, _ = small_model
    pol = MLAssisted(model, w_crit=0, w_urg=0, w_aging=0, w_risk=0)  # all scores equal
    q = [Message(i, f"T{i}", 0, MEDIUM, 0.0, 50.0, 1000) for i in (7, 3, 5)]
    before = list(q)
    assert pol.select(q, GatewayState(0.0, 3, 3000, 1e6)) == 1  # message_id 3
    assert q == before
