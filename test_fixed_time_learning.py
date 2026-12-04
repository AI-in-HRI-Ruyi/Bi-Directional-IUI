import unittest
import numpy as np
from experiments import fixed_time_learning as f
from experiments import trajectory_ablation as t
import replicate as b

class FixedTimeTests(unittest.TestCase):
    def test_separate_attention_cannot_change_mastery(self):
        bank=t.draws(12,3);n=len(bank['groups']);rng=np.random.default_rng(20)
        u={k:rng.random((n,b.H)) for k in ('decision','gain','latency','attention')};u['test']=rng.random((32,n))
        p=f.POLICIES['Full constraints']
        low=f.roll(bank,u,p,.2,1.)['metrics']
        high=f.roll(bank,u,p,.2,2.)['metrics']
        np.testing.assert_array_equal(low[:,[0,3,4,5]],high[:,[0,3,4,5]])
        np.testing.assert_allclose(low[:,1]*2,high[:,1])
    def test_scenario_orientation_and_fixed_exposure(self):
        r=f.run(8,39)
        d=[x['difference_full_minus_unconstrained'] for x in r['scenarios'].values()]
        self.assertEqual(r['instructional_minutes_both_arms'],20)
        self.assertGreater(d[0]['delayed_gain_pp'],0)
        self.assertEqual(d[1]['delayed_gain_pp'],0)
        self.assertLess(d[2]['delayed_gain_pp'],0)
        np.testing.assert_array_equal([r['scenarios'][k]['difference_full_minus_unconstrained']['attention_minutes']
                                        for k in f.SETTINGS],[d[0]['attention_minutes']]*3)
if __name__=='__main__':unittest.main()
