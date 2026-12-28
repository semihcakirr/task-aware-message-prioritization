"""Phase 1 tests: link timing, simulator semantics, FIFO, metrics, workload."""
import math

import numpy as np
import pytest

from taskq.metrics import summarize
from taskq.models import HIGH, LOW, MEDIUM, LinkSchedule, Message, Trace
from taskq.policies import FIFO
from taskq.simulator import SimResult, simulate
from taskq.workload import ScenarioConfig, expected_capacity_bps, generate_trace

MBPS = 1e6


def msg(mid, t, size, deadline=100.0, crit=MEDIUM):
    return Message(mid, f"T{mid}", 0, crit, t, deadline, size)


def make_trace(messages, segments=((0.0, 1 * MBPS),), prop=0.0):
    return Trace(list(messages), LinkSchedule(list(segments)), prop, 1 * MBPS)


# ---------------------------------------------------------------- link model
def test_service_time_units():
    # 125 000 bytes = 1 000 000 bits at 1 Mbps -> exactly 1 s
    link = LinkSchedule([(0.0, 1 * MBPS)])
    assert link.finish_time(2.0, 8 * 125_000) == pytest.approx(3.0)


def test_transmission_spanning_capacity_change():
    # 1 Mbit: 0.5 Mbit sent in [0,1) at 0.5 Mbps, remaining 0.5 Mbit at 2 Mbps -> 0.25 s
    link = LinkSchedule([(0.0, 0.5 * MBPS), (1.0, 2 * MBPS)])
    assert link.finish_time(0.0, 1e6) == pytest.approx(1.25)


def test_outage_pauses_transmission():
    link = LinkSchedule([(0.0, 1 * MBPS), (1.0, 0.0), (3.0, 1 * MBPS)])
    # 1.5 Mbit: 1 Mbit before outage, nothing in [1,3), 0.5 Mbit after -> 3.5 s
    assert link.finish_time(0.0, 1.5e6) == pytest.approx(3.5)
    assert link.capacity_at(2.0) == 0.0


def test_invalid_link_schedules_rejected():
    with pytest.raises(ValueError):
        LinkSchedule([(0.0, 1e6), (1.0, 0.0)])  # ends in permanent outage
    with pytest.raises(ValueError):
        LinkSchedule([(0.5, 1e6)])  # does not start at 0


# ------------------------------------------------------- simulator semantics
def test_fifo_chronological_order():
    trace = make_trace([msg(0, 0.0, 125_000), msg(1, 0.1, 125_000), msg(2, 0.2, 125_000)])
    res = simulate(trace, FIFO())
    starts = [r.tx_start for r in res.records]
    assert starts == pytest.approx([0.0, 1.0, 2.0])
    assert [r.tx_end for r in res.records] == pytest.approx([1.0, 2.0, 3.0])


def test_fifo_tie_break_by_message_id():
    # three messages created at the same instant, given in shuffled order
    trace = make_trace([msg(2, 0.0, 1000), msg(0, 0.0, 1000), msg(1, 0.0, 1000)])
    res = simulate(trace, FIFO())
    order = sorted(res.records, key=lambda r: r.tx_start)
    assert [r.message_id for r in order] == [0, 1, 2]


def test_non_preemptive():
    # long low-priority message starts at t=0 (8 s); urgent one arrives at t=1
    long_msg = msg(0, 0.0, 1_000_000, crit=LOW)
    urgent = msg(1, 1.0, 1000, deadline=1.5, crit=HIGH)
    res = simulate(make_trace([long_msg, urgent]), FIFO())
    r0, r1 = res.records
    assert r0.tx_end == pytest.approx(8.0)
    assert r1.tx_start == pytest.approx(8.0)  # had to wait: no preemption
    assert r1.missed


def test_arrival_at_exact_completion_time_is_candidate():
    trace = make_trace([msg(0, 0.0, 125_000), msg(1, 1.0, 125_000)])
    res = simulate(trace, FIFO())
    assert res.records[1].tx_start == pytest.approx(1.0)


def test_link_idle_gap():
    trace = make_trace([msg(0, 0.0, 125_000), msg(1, 5.0, 125_000)])
    res = simulate(trace, FIFO())
    assert res.records[1].tx_start == pytest.approx(5.0)
    assert res.records[1].wait == pytest.approx(0.0)


def test_deadline_boundary_is_on_time():
    # finishes at 1.0, +0.02 propagation -> received exactly at 1.02 == deadline
    trace = make_trace([msg(0, 0.0, 125_000, deadline=1.02)], prop=0.02)
    rec = simulate(trace, FIFO()).records[0]
    assert rec.received_at == pytest.approx(1.02)
    assert rec.missed is False
    trace2 = make_trace([msg(0, 0.0, 125_000, deadline=1.019)], prop=0.02)
    assert simulate(trace2, FIFO()).records[0].missed is True


def test_capacity_estimate_uses_only_past_feedback():
    # first message is scheduled before any feedback -> nominal prior
    link = [(0.0, 2 * MBPS)]
    trace = make_trace([msg(0, 0.0, 125_000), msg(1, 0.0, 125_000)], segments=link)
    r0, r1 = simulate(trace, FIFO(), ewma_alpha=0.5).records
    assert r0.est_capacity_at_start == pytest.approx(1 * MBPS)
    assert r1.est_capacity_at_start == pytest.approx(0.5 * 1e6 + 0.5 * 2e6)


# ---------------------------------------------------- generated workloads
@pytest.mark.parametrize("load", [0.5, 0.9, 1.2])
def test_conservation_and_causality(load):
    trace = generate_trace(ScenarioConfig(seed=3, load=load, duration_s=60))
    res = simulate(trace, FIFO())
    assert res.n_arrivals == len(trace.messages) == len(res.records) == res.n_decisions
    assert [r.message_id for r in res.records] == [m.message_id for m in trace.messages]
    for r in res.records:
        assert r.created_at <= r.tx_start <= r.tx_end <= r.received_at
    # single link: transmissions never overlap
    by_start = sorted(res.records, key=lambda r: r.tx_start)
    for a, b in zip(by_start, by_start[1:]):
        assert b.tx_start >= a.tx_end - 1e-12


def test_same_seed_same_trace_and_result():
    cfg = ScenarioConfig(seed=7, duration_s=60)
    t1, t2 = generate_trace(cfg), generate_trace(cfg)
    assert t1.messages == t2.messages and t1.link.segments == t2.link.segments
    assert simulate(t1, FIFO()).records == simulate(t2, FIFO()).records


def test_different_seeds_differ():
    a = generate_trace(ScenarioConfig(seed=1, duration_s=60))
    b = generate_trace(ScenarioConfig(seed=2, duration_s=60))
    assert a.messages != b.messages


def test_link_trace_independent_of_load():
    a = generate_trace(ScenarioConfig(seed=5, load=0.5, duration_s=60))
    b = generate_trace(ScenarioConfig(seed=5, load=1.1, duration_s=60))
    assert a.link.segments == b.link.segments


def test_offered_load_close_to_target():
    # average over seeds: realised bits / (duration * analytic mean capacity)
    ratios = []
    for seed in range(10):
        cfg = ScenarioConfig(seed=seed, load=0.8, duration_s=300)
        tr = generate_trace(cfg)
        bits = sum(m.payload_bits for m in tr.messages)
        ratios.append(bits / (cfg.duration_s * expected_capacity_bps(cfg)))
    assert np.mean(ratios) == pytest.approx(0.8, rel=0.1)


def test_messages_well_formed():
    cfg = ScenarioConfig(seed=11, duration_s=60)
    tr = generate_trace(cfg)
    times = [m.created_at for m in tr.messages]
    assert times == sorted(times)
    for m in tr.messages:
        spec = cfg.classes[m.criticality]
        assert 0 <= m.created_at < cfg.duration_s
        assert spec.size_bytes[0] <= m.payload_bytes <= spec.size_bytes[1]
        assert spec.rel_deadline_s[0] <= m.deadline_at - m.created_at <= spec.rel_deadline_s[1]


def test_trace_json_round_trip(tmp_path):
    tr = generate_trace(ScenarioConfig(seed=4, duration_s=30))
    path = tmp_path / "trace.json"
    tr.save_json(path)
    back = Trace.load_json(path)
    assert back.messages == tr.messages and back.link.segments == tr.link.segments
    assert simulate(back, FIFO()).records == simulate(tr, FIFO()).records


# ------------------------------------------------------------------ metrics
def test_metrics_empty_system_is_nan_not_zero():
    s = summarize(SimResult("FIFO", [], 0, 0))
    assert math.isnan(s["critical_miss_rate"]) and math.isnan(s["mean_delay_s"])
    assert math.isnan(s["throughput_mbps"])


def test_metrics_hand_computed():
    msgs = [
        msg(0, 0.0, 125_000, deadline=1.0, crit=HIGH),  # received 1.0 -> on time
        msg(1, 0.0, 125_000, deadline=1.5, crit=HIGH),  # received 2.0 -> miss
    ]
    s = summarize(simulate(make_trace(msgs), FIFO()))
    assert s["critical_miss_rate"] == pytest.approx(0.5)
    assert s["mean_delay_s"] == pytest.approx(1.5)
    assert s["throughput_mbps"] == pytest.approx(1.0)  # 2 Mbit over 2 s
    assert s["goodput_mbps"] == pytest.approx(0.5)
    assert math.isnan(s["miss_rate_low"])
