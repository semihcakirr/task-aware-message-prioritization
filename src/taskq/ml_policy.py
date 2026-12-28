"""ML-assisted task-aware scheduler.

    score = w_crit  * criticality / 2
          + w_urg   * urgency                          (as in RuleBased)
          + w_risk  * risk_boost                       (from the decision tree)
          + w_aging * waiting_time / aging_scale_s

risk_boost = predicted deadline-miss risk if the estimated slack is >= 0,
otherwise 0. Intuition: among messages that can still make their deadline,
send first the ones the model expects to miss if the system carries on as
usual. A message that already cannot make it gets no boost (same reasoning
as the urgency term), but aging still delivers it eventually.

With w_risk = 0 this is exactly the rule-based scheduler, so any difference
between the two comes from the learned risk alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import FEATURE_NAMES, candidate_features

_SLACK = FEATURE_NAMES.index("est_slack_s")
_CRIT = FEATURE_NAMES.index("criticality")
_REMAIN = FEATURE_NAMES.index("remaining_s")
_WAIT = FEATURE_NAMES.index("wait_s")


class FastTree:
    """Exact, vectorised re-implementation of ``DecisionTreeClassifier.predict_proba``.

    sklearn's per-call input validation costs more than the tree itself for
    the small batches seen at each scheduling decision; this walks the same
    fitted tree arrays. Equality with sklearn is checked in the tests.
    """

    def __init__(self, model):
        t = model.tree_
        self.left, self.right = t.children_left, t.children_right
        self.feature, self.threshold = t.feature, t.threshold
        v = t.value[:, 0, :]
        self.p_miss = v[:, 1] / v.sum(axis=1)
        self.depth = model.get_depth()

    def risk(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float32)  # sklearn compares float32 features with the thresholds
        node = np.zeros(len(X), dtype=np.intp)
        rows = np.arange(len(X))
        for _ in range(self.depth):
            internal = self.left[node] != -1
            if not internal.any():
                break
            f = self.feature[node]
            go_left = X[rows, np.where(internal, f, 0)] <= self.threshold[node]
            nxt = np.where(go_left, self.left[node], self.right[node])
            node = np.where(internal, nxt, node)
        return self.p_miss[node]


@dataclass
class MLAssisted:
    model: object  # fitted DecisionTreeClassifier
    w_crit: float = 2.0
    w_urg: float = 1.0
    w_risk: float = 1.0
    w_aging: float = 0.1
    urgency_scale_s: float = 1.0
    aging_scale_s: float = 10.0
    prop_delay_s: float = 0.02
    name: str = "ML-assisted"
    _tree: FastTree = field(init=False, repr=False)

    def __post_init__(self):
        self._tree = FastTree(self.model)

    def scores(self, queue, state) -> np.ndarray:
        X = candidate_features(queue, state, self.prop_delay_s)
        slack = X[:, _SLACK]
        savable = slack >= 0
        urgency = np.where(savable, np.exp(-np.maximum(slack, 0) / self.urgency_scale_s), 0.0)
        risk = np.where(savable, self._tree.risk(X), 0.0)
        return (self.w_crit * X[:, _CRIT] / 2 + self.w_urg * urgency + self.w_risk * risk
                + self.w_aging * X[:, _WAIT] / self.aging_scale_s)

    def select(self, queue, state):
        s = self.scores(queue, state)
        ids = np.fromiter((m.message_id for m in queue), np.int64, len(queue))
        # highest score, ties -> smallest message_id (lexsort: last key is primary)
        return int(np.lexsort((ids, -s))[0])
