"""Decision-time features of a queued candidate message (used by the ML model).

EVERY feature is computable by the gateway at the moment it chooses the next
message: the candidate's own metadata, the current queue, the capacity
estimate from PAST transmissions and arrivals in the recent PAST. Nothing
uses the future link trace, future arrivals or the realised outcome.
The same function is used to build training data and inside the
ML-assisted policy, so training and deployment features cannot diverge.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .models import Message
from .policies import GatewayState

FEATURE_NAMES = (
    "criticality",           # declared task criticality (0 low, 1 medium, 2 high)
    "payload_bytes",         # message size
    "remaining_s",           # deadline_at - now
    "wait_s",                # now - created_at (time already spent in the queue)
    "est_tx_s",              # payload_bits / estimated capacity
    "est_slack_s",           # remaining - est_tx - propagation delay
    "queue_len",             # messages currently queued (incl. this one)
    "backlog_bytes",         # all queued bytes
    "competing_bytes",       # queued bytes of OTHER messages with >= criticality
    "est_drain_s",           # backlog bits / estimated capacity
    "est_capacity_mbps",     # EWMA of achieved throughput of past transmissions
    "recent_arrival_kbytes", # bytes that arrived in the last few seconds (load trend)
)


def candidate_features(queue: Sequence[Message], state: GatewayState, prop_delay_s: float) -> np.ndarray:
    """Return an (len(queue), len(FEATURE_NAMES)) float array, one row per candidate."""
    n = len(queue)
    crit = np.fromiter((m.criticality for m in queue), float, n)
    size = np.fromiter((m.payload_bytes for m in queue), float, n)
    deadline = np.fromiter((m.deadline_at for m in queue), float, n)
    created = np.fromiter((m.created_at for m in queue), float, n)
    cap = max(state.est_capacity_bps, 1.0)

    remaining = deadline - state.now
    est_tx = 8 * size / cap
    # bytes of messages with criticality >= c, minus the candidate itself
    bytes_by_level = np.array([size[crit == c].sum() for c in (0, 1, 2)])
    at_or_above = np.cumsum(bytes_by_level[::-1])[::-1]  # index c -> bytes with level >= c
    competing = at_or_above[crit.astype(int)] - size

    return np.column_stack([
        crit,
        size,
        remaining,
        state.now - created,
        est_tx,
        remaining - est_tx - prop_delay_s,
        np.full(n, state.queue_len, float),
        np.full(n, state.backlog_bytes, float),
        competing,
        np.full(n, 8 * state.backlog_bytes / cap),
        np.full(n, cap / 1e6),
        np.full(n, state.recent_arrival_bytes / 1e3),
    ])
