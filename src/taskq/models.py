"""Core data types: messages, the time-varying link and a complete trace.

Units used everywhere in the project:
- time in seconds (simulation time, never wall-clock time)
- payload in bytes, link capacity in bits per second
"""
from __future__ import annotations

import bisect
import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Criticality levels declared by the sending agent's task.
LOW, MEDIUM, HIGH = 0, 1, 2
CRITICALITY_NAMES = {LOW: "low", MEDIUM: "medium", HIGH: "high"}


@dataclass(frozen=True)
class Message:
    """One application message created by an AI agent.

    ``created_at`` is also the time the message enters the gateway queue
    (agents and gateway are assumed co-located, so no access delay).
    ``deadline_at`` is ABSOLUTE: the message is on time if it is RECEIVED
    at or before this instant (``received_at <= deadline_at``).
    """

    message_id: int
    task_id: str
    agent_id: int
    criticality: int
    created_at: float
    deadline_at: float
    payload_bytes: int

    @property
    def payload_bits(self) -> int:
        return 8 * self.payload_bytes


class LinkSchedule:
    """Piecewise-constant link capacity: ``segments[i] = (start_time, capacity_bps)``.

    Segment i is valid on ``[start_i, start_{i+1})``; the last segment lasts
    forever, so it must have a positive capacity (otherwise a transmission
    could never finish). Capacity 0 inside the schedule models an outage.
    """

    def __init__(self, segments: list[tuple[float, float]]):
        if not segments or segments[0][0] != 0.0:
            raise ValueError("link schedule must start at time 0")
        starts = [s for s, _ in segments]
        if any(b <= a for a, b in zip(starts, starts[1:])):
            raise ValueError("segment start times must be strictly increasing")
        if any(c < 0 for _, c in segments):
            raise ValueError("capacity cannot be negative")
        if segments[-1][1] <= 0:
            raise ValueError("last segment must have positive capacity")
        self.segments = [(float(s), float(c)) for s, c in segments]
        self._starts = [s for s, _ in self.segments]

    def _index(self, t: float) -> int:
        return bisect.bisect_right(self._starts, t) - 1

    def capacity_at(self, t: float) -> float:
        """True link capacity at time t (the simulator's ground truth)."""
        return self.segments[self._index(t)][1]

    def finish_time(self, start: float, bits: float) -> float:
        """Time when ``bits`` finish transmitting if sending starts at ``start``.

        Integrates the piecewise-constant capacity exactly, so a transmission
        that spans a capacity change or an outage is handled correctly.
        """
        if bits <= 0:
            return start
        i = self._index(start)
        t, remaining = start, float(bits)
        while True:
            cap = self.segments[i][1]
            seg_end = self.segments[i + 1][0] if i + 1 < len(self.segments) else math.inf
            if cap > 0:
                can_send = cap * (seg_end - t)
                if can_send >= remaining:
                    return t + remaining / cap
                remaining -= can_send
            t = seg_end
            i += 1

    def to_list(self) -> list[list[float]]:
        return [[s, c] for s, c in self.segments]


@dataclass
class Trace:
    """Everything a policy needs to be evaluated: identical for every policy.

    A trace is generated once from a seed and then replayed for FIFO, EDF,
    rule-based and ML-assisted scheduling, so the ONLY difference between
    runs is the scheduling decision.
    """

    messages: list[Message]
    link: LinkSchedule
    prop_delay_s: float
    nominal_capacity_bps: float
    config: dict = field(default_factory=dict)

    def save_json(self, path: str | Path) -> None:
        data = {
            "config": self.config,
            "prop_delay_s": self.prop_delay_s,
            "nominal_capacity_bps": self.nominal_capacity_bps,
            "link_segments": self.link.to_list(),
            "messages": [asdict(m) for m in self.messages],
        }
        Path(path).write_text(json.dumps(data, indent=1), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> "Trace":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            messages=[Message(**m) for m in data["messages"]],
            link=LinkSchedule([tuple(s) for s in data["link_segments"]]),
            prop_delay_s=data["prop_delay_s"],
            nominal_capacity_bps=data["nominal_capacity_bps"],
            config=data["config"],
        )
