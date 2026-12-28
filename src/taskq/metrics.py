"""Evaluation metrics, computed identically for every policy.

Definitions:
- deadline miss: ``received_at > deadline_at``; every message is delivered
  in this model (the queue always drains), so the denominator is all
  messages of the class.
- delay: ``received_at - created_at`` (queueing + transmission + propagation).
- throughput: all delivered payload bits / measurement window; goodput:
  bits of ON-TIME messages / the same window. Window = [0, last reception].
- Undefined values (e.g. no messages of a class) are reported as NaN,
  never as 0.
"""
from __future__ import annotations

import math

import numpy as np

from .models import CRITICALITY_NAMES, HIGH
from .simulator import SimResult


def _rate(num: int, den: int) -> float:
    return num / den if den else math.nan


def _mean(x) -> float:
    return float(np.mean(x)) if len(x) else math.nan


def _p95(x) -> float:
    return float(np.percentile(x, 95)) if len(x) else math.nan


def summarize(result: SimResult) -> dict:
    recs = result.records
    out: dict = {"policy": result.policy, "n_messages": len(recs)}
    delays = [r.delay for r in recs]
    out["miss_rate_all"] = _rate(sum(r.missed for r in recs), len(recs))
    out["mean_delay_s"] = _mean(delays)
    out["p95_delay_s"] = _p95(delays)

    window = max((r.received_at for r in recs), default=0.0)
    bits = sum(8 * r.payload_bytes for r in recs)
    good_bits = sum(8 * r.payload_bytes for r in recs if not r.missed)
    out["throughput_mbps"] = bits / window / 1e6 if window > 0 else math.nan
    out["goodput_mbps"] = good_bits / window / 1e6 if window > 0 else math.nan

    for level, name in CRITICALITY_NAMES.items():
        cls = [r for r in recs if r.criticality == level]
        d = [r.delay for r in cls]
        out[f"n_{name}"] = len(cls)
        out[f"miss_rate_{name}"] = _rate(sum(r.missed for r in cls), len(cls))
        out[f"mean_delay_{name}_s"] = _mean(d)
        out[f"p95_delay_{name}_s"] = _p95(d)
        out[f"max_wait_{name}_s"] = max((r.wait for r in cls), default=math.nan)
    out["critical_miss_rate"] = out[f"miss_rate_{CRITICALITY_NAMES[HIGH]}"]
    return out
