import unittest
import numpy as np
from experiments import trajectory_ablation as a

class TrajectoryAblationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=a.draws(10000,24)
        cls.test=a.draws(20000,48)

    def test_four_boundaries_dissociate_in_generated_rounds(self):
        audit=a.audit_independence(self.test)
        self.assertEqual(audit['observed_profiles'],16)
        self.assertEqual(audit['examined_rounds'],4608)
        self.assertGreater(min(audit['profile_counts'].values()),0)

    def test_complete_report_does_not_imply_teacher_acts(self):
        i=a.PROFILES.index((True,True,True,False,True))
        self.assertEqual(tuple(a.LUT[i]),(1,1,0,1,1,0))

    def test_policy_grid_and_retained_gates(self):
        results=a.fit(self.train,'resource_tradeoff',.03)
        self.assertEqual(a.CANDS.shape,(81,4))
        for arm,(_,policy,scores) in results.items():
            self.assertTrue(any(np.array_equal(row,policy) for row in a.CANDS))
            for i,k in enumerate(a.NAMES):
                if k not in a.ARMS[arm]:self.assertGreaterEqual(scores[i],a.TAU[i])

    def test_paired_rollouts_are_repeatable(self):
        x=a.rollouts([.35,.65,.95,.35],self.test,'resource_tradeoff')
        y=a.rollouts([.35,.65,.95,.35],self.test,'resource_tradeoff')
        np.testing.assert_array_equal(x['AUBTC'],y['AUBTC'])

if __name__=='__main__':unittest.main()
