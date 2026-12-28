"""Phase 3 tests: decision-time features, no future leakage, data collection."""
import numpy as np
import pytest

from taskq.features import FEATURE_NAMES, candidate_features
from taskq.models import HIGH, LOW, MEDIUM, LinkSchedule, Message, Trace
from taskq.policies import FIFO, GatewayState
from taskq.simulator import RECENT_WINDOW_S, simulate
from taskq.workload import ScenarioConfig, generate_trace

F = {name: i for i, name in enumerate(FEATURE_NAMES)}


def msg(mid, t, size, deadline=100.0, crit=MEDIUM):
    return Message(mid, f"T{mid}", 0, crit, t, deadline, size)


def test_feature_values_hand_computed():
    q = [msg(0, 1.0, 125_000, deadline=5.0, crit=HIGH),
         msg(1, 2.0, 1_000, deadline=9.0, crit=LOW),
         msg(2, 2.5, 10_000, deadline=4.0, crit=MEDIUM)]
    st = GatewayState(now=3.0, queue_len=3, backlog_bytes=136_000, est_capacity_bps=1e6,
                      recent_arrival_bytes=11_000)
    X = candidate_features(q, st, prop_delay_s=0.02)
    assert X.shape == (3, len(FEATURE_NAMES))
    r = X[0]
    assert r[F["remaining_s"]] == pytest.approx(2.0)
    assert r[F["wait_s"]] == pytest.approx(2.0)
    assert r[F["est_tx_s"]] == pytest.approx(1.0)
    assert r[F["est_slack_s"]] == pytest.approx(2.0 - 1.0 - 0.02)
    assert r[F["est_drain_s"]] == pytest.approx(8 * 136_000 / 1e6)
    assert r[F["recent_arrival_kbytes"]] == pytest.approx(11.0)
    # competing bytes = OTHER queued messages with criticality >= own
    assert X[0, F["competing_bytes"]] == 0            # nothing is above HIGH
    assert X[1, F["competing_bytes"]] == 135_000      # LOW competes with everyone else
    assert X[2, F["competing_bytes"]] == 125_000      # MEDIUM competes with the HIGH one


def _decisions(trace):
    seen = []
    simulate(trace, FIFO(), on_decision=lambda q, s: seen.append(
        (s.now, candidate_features(q, s, trace.prop_delay_s).copy())))
    return seen


def test_no_future_information_in_features():
    """Changing ONLY the future (arrivals and link after T) must not change any
    feature observed at a decision before T."""
    base = generate_trace(ScenarioConfig(seed=2001, load=0.7, duration_s=60))
    T = 30.0
    future_link = [(s, c) for s, c in base.link.segments if s < T] + [(T, 0.3e6), (T + 5, 9e6)]
    changed = Trace(
        messages=[m for m in base.messages if m.created_at < T],  # all future arrivals removed
        link=LinkSchedule(future_link),
        prop_delay_s=base.prop_delay_s,
        nominal_capacity_bps=base.nominal_capacity_bps,
    )
    a = [d for d in _decisions(base) if d[0] < T]
    b = [d for d in _decisions(changed) if d[0] < T]
    # decisions whose preceding transmission ended before T are identical
    assert len(a) > 50 and len(a) == len(b)
    for (ta, xa), (tb, xb) in zip(a, b):
        assert ta == tb
        np.testing.assert_array_equal(xa, xb)


def test_recent_arrival_window_counts_only_past():
    msgs = [msg(0, 0.0, 1_000_000), msg(1, 0.5, 2_000), msg(2, 1.0, 3_000), msg(3, 9.0, 4_000)]
    trace = Trace(msgs, LinkSchedule([(0.0, 1e6)]), 0.0, 1e6)
    seen = []
    simulate(trace, FIFO(), on_decision=lambda q, s: seen.append((s.now, s.recent_arrival_bytes)))
    # t=0: only msg0 arrived; t=8 (msg0 done): msgs 1,2 arrived > RECENT_WINDOW_S ago -> 0
    assert seen[0] == (0.0, 1_000_000)
    assert seen[1][0] == pytest.approx(8.0) and seen[1][1] == 0
    assert RECENT_WINDOW_S < 7.0


def test_observer_does_not_change_simulation():
    trace = generate_trace(ScenarioConfig(seed=2002, load=0.9, duration_s=60))
    plain = simulate(trace, FIFO())
    observed = simulate(trace, FIFO(), on_decision=lambda q, s: candidate_features(q, s, 0.02))
    assert plain.records == observed.records


def test_collect_labels_match_simulation(monkeypatch):
    from taskq import ml
    df = ml.collect(seed=1001, load=0.7, reference="fifo", per_decision=2)
    trace = generate_trace(ScenarioConfig(seed=1001, load=0.7))
    missed = {r.message_id: int(r.missed) for r in simulate(trace, FIFO()).records}
    assert (df["y"] == df["message_id"].map(missed)).all()
    assert list(df.columns[: len(FEATURE_NAMES)]) == list(FEATURE_NAMES)
    # deterministic: same call -> same samples
    df2 = ml.collect(seed=1001, load=0.7, reference="fifo", per_decision=2)
    assert df.equals(df2)
