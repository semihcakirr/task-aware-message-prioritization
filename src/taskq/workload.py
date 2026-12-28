"""Synthetic, seed-reproducible workload and mobile-link traces.

These are SYNTHETIC agent workloads (no real LLM traffic). All numbers below
are explicit modelling assumptions.

Randomness: one ``numpy.random.SeedSequence(seed)`` is split into two
independent streams, one for the link and one for the messages. Therefore
the link trace for a given seed is identical at every offered load, and no
scheduling policy ever touches either stream.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .models import HIGH, LOW, MEDIUM, LinkSchedule, Message, Trace


@dataclass(frozen=True)
class ClassSpec:
    """Message properties for one criticality level."""

    task_share: float  # long-run fraction of agent time spent on tasks of this level
    size_bytes: tuple[int, int]  # uniform range for payload size
    rel_deadline_s: tuple[float, float]  # uniform range for (deadline - creation)


def default_classes() -> dict[int, ClassSpec]:
    return {
        # small, urgent control / coordination messages
        HIGH: ClassSpec(0.25, (500, 4_000), (0.3, 0.8)),
        # ordinary agent requests / responses
        MEDIUM: ClassSpec(0.45, (8_000, 64_000), (1.0, 3.0)),
        # bulk updates (context sync, logs, model/data uploads)
        LOW: ClassSpec(0.30, (100_000, 400_000), (5.0, 15.0)),
    }


@dataclass(frozen=True)
class ScenarioConfig:
    seed: int = 1
    duration_s: float = 120.0  # messages are created only in [0, duration_s)
    n_agents: int = 6
    load: float = 0.8  # offered load = mean arrival bit rate / mean link capacity
    task_mean_duration_s: float = 5.0  # an agent switches task after Exp(mean) time
    # bursty arrivals: time split into slots; a slot is a burst with prob burst_fraction
    burst_slot_s: float = 2.0
    burst_fraction: float = 0.2
    burst_multiplier: float = 3.0  # rate in a burst slot relative to the long-run mean
    # link: 2-state (good / bad) Markov chain, one state per link slot
    link_slot_s: float = 1.0
    good_capacity_bps: tuple[float, float] = (4e6, 8e6)
    bad_capacity_bps: tuple[float, float] = (0.5e6, 2e6)
    p_good_to_bad: float = 0.10
    p_bad_to_good: float = 0.30
    p_outage_in_bad: float = 0.20  # a bad slot is a full outage (0 bps) with this prob
    prop_delay_s: float = 0.02  # fixed one-way delay added after transmission ends
    classes: dict[int, ClassSpec] = field(default_factory=default_classes)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["classes"] = {str(k): asdict(v) for k, v in self.classes.items()}
        return d


def expected_capacity_bps(cfg: ScenarioConfig) -> float:
    """Long-run mean capacity of the Markov link model (analytic, not sampled)."""
    pi_bad = cfg.p_good_to_bad / (cfg.p_good_to_bad + cfg.p_bad_to_good)
    good = np.mean(cfg.good_capacity_bps)
    bad = (1 - cfg.p_outage_in_bad) * np.mean(cfg.bad_capacity_bps)
    return float((1 - pi_bad) * good + pi_bad * bad)


def expected_message_bits(cfg: ScenarioConfig) -> float:
    total_share = sum(c.task_share for c in cfg.classes.values())
    return float(
        sum(c.task_share / total_share * 8 * np.mean(c.size_bytes) for c in cfg.classes.values())
    )


def generate_link(cfg: ScenarioConfig, rng: np.random.Generator) -> LinkSchedule:
    """Link trace for 2*duration_s, then a final 'good' segment that lasts forever.

    The final segment (mean good capacity) guarantees that the queue always
    drains; it is reported as an assumption of the model.
    """
    n_slots = int(np.ceil(2 * cfg.duration_s / cfg.link_slot_s))
    pi_bad = cfg.p_good_to_bad / (cfg.p_good_to_bad + cfg.p_bad_to_good)
    bad = rng.random() < pi_bad  # start in the stationary distribution
    segments = []
    for k in range(n_slots):
        if bad:
            if rng.random() < cfg.p_outage_in_bad:
                cap = 0.0
            else:
                cap = rng.uniform(*cfg.bad_capacity_bps)
        else:
            cap = rng.uniform(*cfg.good_capacity_bps)
        segments.append((k * cfg.link_slot_s, cap))
        flip = cfg.p_bad_to_good if bad else cfg.p_good_to_bad
        if rng.random() < flip:
            bad = not bad
    segments.append((n_slots * cfg.link_slot_s, float(np.mean(cfg.good_capacity_bps))))
    return LinkSchedule(segments)


def _agent_tasks(cfg, rng, agent: int) -> list[tuple[float, str, int]]:
    """Task timeline of one agent: list of (start_time, task_id, criticality)."""
    levels = sorted(cfg.classes)
    shares = np.array([cfg.classes[c].task_share for c in levels], dtype=float)
    shares /= shares.sum()
    tasks, t, k = [], 0.0, 0
    while t < cfg.duration_s:
        crit = int(levels[rng.choice(len(levels), p=shares)])
        tasks.append((t, f"A{agent}-T{k}", crit))
        t += rng.exponential(cfg.task_mean_duration_s)
        k += 1
    return tasks


def generate_messages(cfg: ScenarioConfig, rng: np.random.Generator) -> list[Message]:
    nominal_cap = expected_capacity_bps(cfg)
    mean_rate = cfg.load * nominal_cap / expected_message_bits(cfg)  # messages / s

    # Burst modulation that keeps the long-run mean rate equal to mean_rate.
    f, m = cfg.burst_fraction, cfg.burst_multiplier
    if f * m > 1:
        raise ValueError("burst_fraction * burst_multiplier must be <= 1")
    normal_mult = (1 - f * m) / (1 - f) if f < 1 else 0.0

    tasks = [_agent_tasks(cfg, rng, a) for a in range(cfg.n_agents)]
    task_starts = [[s for s, _, _ in tl] for tl in tasks]

    raw = []  # (created_at, agent)
    n_slots = int(np.ceil(cfg.duration_s / cfg.burst_slot_s))
    for k in range(n_slots):
        t0 = k * cfg.burst_slot_s
        t1 = min(t0 + cfg.burst_slot_s, cfg.duration_s)
        mult = m if rng.random() < f else normal_mult
        n = rng.poisson(mean_rate * mult * (t1 - t0))
        times = np.sort(rng.uniform(t0, t1, size=n))
        agents = rng.integers(0, cfg.n_agents, size=n)
        raw.extend(zip(times.tolist(), agents.tolist()))
    raw.sort(key=lambda x: x[0])  # stable: generation order breaks exact ties

    messages = []
    for mid, (t, agent) in enumerate(raw):
        idx = int(np.searchsorted(task_starts[agent], t, side="right") - 1)
        _, task_id, crit = tasks[agent][idx]
        spec = cfg.classes[crit]
        size = int(rng.integers(spec.size_bytes[0], spec.size_bytes[1] + 1))
        rel = float(rng.uniform(*spec.rel_deadline_s))
        messages.append(Message(mid, task_id, int(agent), crit, t, t + rel, size))
    return messages


def generate_trace(cfg: ScenarioConfig) -> Trace:
    link_ss, msg_ss = np.random.SeedSequence(cfg.seed).spawn(2)
    link = generate_link(cfg, np.random.default_rng(link_ss))
    messages = generate_messages(cfg, np.random.default_rng(msg_ss))
    return Trace(
        messages=messages,
        link=link,
        prop_delay_s=cfg.prop_delay_s,
        nominal_capacity_bps=expected_capacity_bps(cfg),
        config=cfg.to_dict(),
    )
