"""Focused checks for follow-up workload, score and experimental controls.
Run: PYTHONPATH=src python -m unittest discover -s tests -p test_phase5.py
"""
import unittest
import numpy as np
from taskq.phase5 import (make_trace, alternative_features, base_scores, Boost,
                          legacy_model, PARAMS, TRAIN, VAL, TEST)
from taskq.policies import RuleBased, GatewayState
from taskq.simulator import simulate
from taskq.ml_policy import MLAssisted
from taskq.workload import ScenarioConfig,generate_trace

class FollowUpTests(unittest.TestCase):
    def test_splits(self):
        self.assertFalse(set(TRAIN)&set(VAL) or set(TRAIN)&set(TEST) or set(TEST)&set(VAL))
        self.assertFalse(set(range(4500,4532)) & (set(TRAIN)|set(VAL)|set(TEST)))
    def test_load_scales_and_trace_determinism(self):
        for n in (6,12,18,24):
            a=make_trace(3000,n,'original')
            b=make_trace(3000,n,'diverse')
            self.assertAlmostEqual(a.config['load'],.3*n/6)
            self.assertEqual(a.link.to_list(),b.link.to_list())
            self.assertEqual(a.messages,make_trace(3000,n,'original').messages)
            self.assertEqual([(m.message_id,m.created_at,m.agent_id,m.criticality) for m in a.messages],
                             [(m.message_id,m.created_at,m.agent_id,m.criticality) for m in b.messages])
    def test_alternative_and_old_rule_equivalence(self):
        t=make_trace(3001,12,'diverse')
        q=t.messages[:20]; now=max(m.created_at for m in q)
        st=GatewayState(now,len(q),sum(m.payload_bytes for m in q),4e6,10000)
        X,Z,alt=alternative_features(q,st)
        winner=RuleBased(**PARAMS).select(q,st)
        self.assertEqual(np.argmax(base_scores(X)),winner)
        self.assertTrue((alt!=np.arange(len(q))).all())
        self.assertTrue((alt[np.arange(len(q))!=winner]==winner).all())
        self.assertTrue(np.array_equal(Z[:,12],X[alt,4]))
        self.assertEqual(Boost('rule').select(q,st),winner)
    def test_all_messages_delivered(self):
        t=make_trace(3001,24,'diverse')
        r=simulate(t,Boost('heuristic',1.))
        self.assertEqual(len(r.records),len(t.messages))
        self.assertEqual([x.message_id for x in r.records],[m.message_id for m in t.messages])
        self.assertEqual(sum(x.payload_bytes for x in r.records),sum(m.payload_bytes for m in t.messages))
        self.assertTrue(all(x.created_at<=x.tx_start<=x.tx_end<=x.received_at for x in r.records))
    def test_legacy_reproduces_original_model_reference(self):
        t=generate_trace(ScenarioConfig(seed=2000,load=.9))
        m=legacy_model()
        r=simulate(t,MLAssisted(m,w_risk=0))
        b=simulate(t,RuleBased(**PARAMS))
        self.assertEqual([x.tx_start for x in r.records],[x.tx_start for x in b.records])

if __name__=='__main__':unittest.main()
