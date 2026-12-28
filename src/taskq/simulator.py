"""Deterministic discrete-event simulation of the gateway and the mobile link.

Model:
- One shared gateway queue of complete application messages; the policy
  decides the order (the queue itself has no built-in order).
- One link; at most one message is being transmitted at any time.
- NON-PREEMPTIVE: once a message starts, it is sent to the end, even if a
  more urgent message arrives meanwhile.
- WORK-CONSERVING: whenever the link is idle and the queue is not empty,
  the policy must pick a message (also during an outage; the message then
  simply makes no progress until capacity returns).
- Transmission time integrates the true time-varying capacity exactly.
- ``received_at = tx_end + prop_delay_s``; the deadline is checked against
  ``received_at`` and a message is on time when ``received_at <= deadline_at``.

Event ordering at the same timestamp is fixed: transmission completion,
then arrivals, then the scheduling decision. So a message that arrives at
exactly the instant the link frees up is already a candidate.

Gateway capacity estimate: an exponentially weighted moving average (EWMA)
of the throughput ACHIEVED by completed transmissions (bits / duration).
It uses only past feedback, as in the proposal's "link feedback" arrow.
"""
from __future__ import annotations

import heapq
from collections import deque
from dataclasses import dataclass

from .models import Message, Trace
from .policies import GatewayState, Policy

_TX_COMPLETE, _ARRIVAL, _DISPATCH = 0, 1, 2


@dataclass(frozen=True)
class Record:
    """Outcome of one message plus the gateway state when it was scheduled."""

    message_id: int
    task_id: str
    agent_id: int
    criticality: int
    payload_bytes: int
    created_at: float
    deadline_at: float
    tx_start: float
    tx_end: float
    received_at: float
    queue_len_at_start: int  # queue length (incl. this message) at the decision
    est_capacity_at_start: float

    @property
    def delay(self) -> float:
        return self.received_at - self.created_at

    @property
    def wait(self) -> float:
        return self.tx_start - self.created_at

    @property
    def missed(self) -> bool:
        return self.received_at > self.deadline_at


@dataclass
class SimResult:
    policy: str
    records: list[Record]  # sorted by message_id
    n_arrivals: int
    n_decisions: int


RECENT_WINDOW_S = 2.0  # window for GatewayState.recent_arrival_bytes


def simulate(trace: Trace, policy: Policy, ewma_alpha: float = 0.3, on_decision=None) -> SimResult:
    """Run one trace under one policy.

    ``on_decision(queue, state)``, if given, is called at every scheduling
    decision BEFORE the policy chooses, with exactly the information the
    policy sees (used to record ML training observations). It must not
    modify the queue.
    """
    events: list[tuple[float, int, int, object]] = []
    recent: deque[tuple[float, int]] = deque()  # (arrival time, bytes) in the window
    recent_bytes = 0
    seq = 0

    def push(t, kind, payload=None):
        nonlocal seq
        heapq.heappush(events, (t, kind, seq, payload))
        seq += 1

    for m in trace.messages:
        push(m.created_at, _ARRIVAL, m)

    queue: list[Message] = []
    backlog = 0
    busy = False
    dispatch_pending = False
    est_cap = trace.nominal_capacity_bps  # prior before any feedback
    in_flight: dict[int, tuple] = {}
    records: list[Record] = []
    n_decisions = 0

    while events:
        now, kind, _, payload = heapq.heappop(events)

        if kind == _ARRIVAL:
            queue.append(payload)
            backlog += payload.payload_bytes
            recent.append((now, payload.payload_bytes))
            recent_bytes += payload.payload_bytes
            if not busy and not dispatch_pending:
                push(now, _DISPATCH)
                dispatch_pending = True

        elif kind == _TX_COMPLETE:
            m, start, qlen, cap_est = in_flight.pop(payload)
            duration = now - start
            if duration > 0:
                achieved = m.payload_bits / duration
                est_cap = (1 - ewma_alpha) * est_cap + ewma_alpha * achieved
            records.append(
                Record(
                    m.message_id, m.task_id, m.agent_id, m.criticality, m.payload_bytes,
                    m.created_at, m.deadline_at, start, now, now + trace.prop_delay_s,
                    qlen, cap_est,
                )
            )
            busy = False
            if queue and not dispatch_pending:
                push(now, _DISPATCH)
                dispatch_pending = True

        else:  # _DISPATCH
            dispatch_pending = False
            if busy or not queue:
                continue
            while recent and recent[0][0] <= now - RECENT_WINDOW_S:
                recent_bytes -= recent.popleft()[1]
            state = GatewayState(now, len(queue), backlog, est_cap, recent_bytes)
            if on_decision is not None:
                on_decision(queue, state)
            idx = policy.select(queue, state)
            m = queue.pop(idx)
            backlog -= m.payload_bytes
            n_decisions += 1
            busy = True
            finish = trace.link.finish_time(now, m.payload_bits)
            in_flight[m.message_id] = (m, now, state.queue_len, est_cap)
            push(finish, _TX_COMPLETE, m.message_id)

    if queue or in_flight:  # cannot happen with a valid LinkSchedule
        raise RuntimeError("simulation ended with undelivered messages")
    records.sort(key=lambda r: r.message_id)
    return SimResult(policy.name, records, len(trace.messages), n_decisions)
