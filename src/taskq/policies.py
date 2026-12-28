"""Scheduling policies: which queued message is handed to the link next.

A policy only sees what the gateway knows at decision time (the queued
messages and a ``GatewayState``); it never sees the future link trace or
future arrivals. Every policy breaks ties deterministically by message_id.

FIFO, EDF and the rule-based task-aware policy are here. The ML-assisted
policy is in ml_policy.py and uses the same interface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, Sequence

from .models import Message


@dataclass(frozen=True)
class GatewayState:
    """Information available to the gateway when it makes a choice."""

    now: float
    queue_len: int
    backlog_bytes: int
    est_capacity_bps: float  # from feedback of PAST transmissions only
    recent_arrival_bytes: int = 0  # bytes that arrived in the last RECENT_WINDOW_S (past only)


class Policy(Protocol):
    name: str

    def select(self, queue: Sequence[Message], state: GatewayState) -> int:
        """Return the index (into ``queue``) of the message to send next."""
        ...


class FIFO:
    """First-in-first-out: earliest gateway arrival first."""

    name = "FIFO"

    def select(self, queue, state):
        return min(range(len(queue)), key=lambda i: (queue[i].created_at, queue[i].message_id))


class EDF:
    """Earliest-deadline-first: smallest absolute deadline first."""

    name = "EDF"

    def select(self, queue, state):
        return min(range(len(queue)), key=lambda i: (queue[i].deadline_at, queue[i].message_id))


def estimated_slack(m: Message, state: GatewayState, prop_delay_s: float) -> float:
    """Time to spare if ``m`` were sent now, using only the gateway's estimate.

    slack = deadline - (now + estimated transmission time + propagation delay).
    Negative slack means the gateway expects the message to miss anyway.
    """
    cap = max(state.est_capacity_bps, 1.0)
    return m.deadline_at - (state.now + m.payload_bits / cap + prop_delay_s)


@dataclass
class RuleBased:
    """Transparent task-aware score without ML (higher score is sent first).

        score = w_crit  * criticality / 2                (in [0, 1])
              + w_urg   * urgency                         (in [0, 1])
              + w_aging * waiting_time / aging_scale_s    (grows without bound)

    urgency = exp(-slack / urgency_scale_s) if slack >= 0, else 0.
    A message whose estimated slack is already negative gets NO urgency
    bonus: rushing it cannot save its deadline and would delay messages
    that can still make it. Such a message is still sent eventually,
    because the aging term keeps growing while the other two terms are
    bounded; this limits starvation (it is not a formal hard bound,
    because the link capacity itself can drop to 0 for a while).
    """

    w_crit: float = 1.0
    w_urg: float = 1.0
    w_aging: float = 1.0
    urgency_scale_s: float = 1.0
    aging_scale_s: float = 10.0
    prop_delay_s: float = 0.02
    name: str = "Rule-based"

    def score(self, m: Message, state: GatewayState) -> float:
        slack = estimated_slack(m, state, self.prop_delay_s)
        urgency = math.exp(-slack / self.urgency_scale_s) if slack >= 0 else 0.0
        aging = (state.now - m.created_at) / self.aging_scale_s
        return self.w_crit * m.criticality / 2 + self.w_urg * urgency + self.w_aging * aging

    def select(self, queue, state):
        # max score; ties -> smaller message_id
        return min(range(len(queue)), key=lambda i: (-self.score(queue[i], state), queue[i].message_id))
