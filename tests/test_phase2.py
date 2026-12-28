"""Phase 2 tests: EDF, rule-based scoring and aging, fair-comparison invariants."""
import pytest

from taskq.models import HIGH, LOW, MEDIUM, LinkSchedule, Message, Trace
from taskq.policies import EDF, FIFO, GatewayState, RuleBased, estimated_slack
from taskq.simulator import simulate
from taskq.splits import TEST_SEEDS, TRAIN_SEEDS, VAL_SEEDS
from taskq.workload import ScenarioConfig, generate_trace

MBPS = 1e6


def msg(mid, t, size, deadline=100.0, crit=MEDIUM):
    return Message(mid, f"T{mid}", 0, crit, t, deadline, size)


def make_trace(messages, cap=1 * MBPS, prop=0.0):
    return Trace(list(messages), LinkSchedule([(0.0, cap)]), prop, cap)


def state(now=0.0, cap=1 * MBPS, queue=()):
    return GatewayState(now, len(queue), sum(m.payload_bytes for m in queue), cap)


# ------------------------------------------------------------------------ EDF
def test_edf_orders_queued_messages_by_deadline():
    # first message occupies the link; the other three are ALL queued when it frees
    msgs = [msg(0, 0.0, 125_000, deadline=50),
            msg(1, 0.1, 1000, deadline=9), msg(2, 0.2, 1000, deadline=3), msg(3, 0.3, 1000, deadline=6)]
    res = simulate(make_trace(msgs), EDF())
    order = [r.message_id for r in sorted(res.records, key=lambda r: r.tx_start)]
    assert order == [0, 2, 3, 1]


def test_edf_tie_break_by_message_id():
    q = [msg(5, 0.0, 1000, deadline=2), msg(3, 0.0, 1000, deadline=2)]
    assert EDF().select(q, state(queue=q)) == 1


# ----------------------------------------------------------------- rule-based
def test_slack_uses_estimated_capacity():
    m = msg(0, 0.0, 125_000, deadline=3.0)  # 1 Mbit
    assert estimated_slack(m, state(now=1.0, cap=0.5 * MBPS), prop_delay_s=0.0) == pytest.approx(0.0)


def test_criticality_breaks_otherwise_equal_messages():
    q = [msg(0, 0.0, 1000, deadline=50, crit=LOW), msg(1, 0.0, 1000, deadline=50, crit=HIGH)]
    assert RuleBased().select(q, state(queue=q)) == 1


def test_urgent_medium_beats_relaxed_high():
    # same size; medium has ~0 slack, high has a lot of slack
    q = [msg(0, 0.0, 1000, deadline=30.0, crit=HIGH), msg(1, 0.0, 1000, deadline=0.03, crit=MEDIUM)]
    assert RuleBased().select(q, state(queue=q)) == 1


def test_hopeless_message_gets_no_urgency_bonus():
    rb = RuleBased(w_crit=0, w_aging=0)
    hopeless = msg(0, 0.0, 1000, deadline=0.001)  # cannot make it
    assert rb.score(hopeless, state(now=0.0)) == 0.0


def test_aging_score_grows_with_wait():
    rb = RuleBased(w_crit=0, w_urg=0, aging_scale_s=10)
    m = msg(0, 0.0, 1000)
    assert rb.score(m, state(now=5.0)) == pytest.approx(0.5)
    assert rb.score(m, state(now=20.0)) == pytest.approx(2.0)


def test_select_does_not_mutate_queue():
    q = [msg(i, 0.0, 1000 * (i + 1), deadline=5 - i, crit=i % 3) for i in range(4)]
    before = list(q)
    for pol in (FIFO(), EDF(), RuleBased()):
        idx = pol.select(q, state(queue=q))
        assert 0 <= idx < len(q) and q == before


def test_aging_prevents_starvation_under_continuous_high_load():
    # One low message, then an OVERLOADING stream of high messages: one every
    # 10 ms, each needing 12 ms of link time, for 10 s. A high message is always
    # queued, so without aging the low message waits until all 1000 are sent
    # (~12 s). With aging (scale 2 s) it overtakes once it has waited ~2 s
    # longer than the oldest queued high message (criticality bonus = 1.0).
    low = msg(0, 0.0, 1000, deadline=1000, crit=LOW)
    stream = [msg(i, 0.01 * (i - 1), 1500, deadline=1000, crit=HIGH) for i in range(1, 1001)]
    trace = make_trace([low] + stream, cap=1 * MBPS)
    no_aging = simulate(trace, RuleBased(w_aging=0)).records[0]
    aging = simulate(trace, RuleBased(w_aging=1, aging_scale_s=2.0)).records[0]
    assert no_aging.wait > 11.0
    assert aging.wait < 4.0


# ------------------------------------------------------- fair comparison
def test_all_policies_see_identical_arrivals():
    trace = generate_trace(ScenarioConfig(seed=2000, load=0.7, duration_s=60))
    results = [simulate(trace, p) for p in (FIFO(), EDF(), RuleBased())]
    base = [(r.message_id, r.created_at, r.deadline_at, r.payload_bytes) for r in results[0].records]
    for res in results[1:]:
        assert [(r.message_id, r.created_at, r.deadline_at, r.payload_bytes) for r in res.records] == base


def test_seed_splits_disjoint():
    assert not set(TRAIN_SEEDS) & set(TEST_SEEDS)
    assert not set(VAL_SEEDS) & set(TEST_SEEDS)
    assert not set(TRAIN_SEEDS) & set(VAL_SEEDS)
