import unittest
import numpy as np
import replicate as base
from experiments import followup as f

class FollowupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=base.generate(24,2681)
        pi,_=base.fit_policies(cls.train)
        cls.pi={k:v for k,v in pi.items() if k!='bc'}

    def test_ablation_full_matches_reference(self):
        g=f.candidate_grid(self.train)
        np.testing.assert_array_equal(f.choose(g,(),.035)[2],self.pi['full'])
        np.testing.assert_array_equal(f.choose(g,f.NAMES,.035)[2],self.pi['unconstrained'])
        for drop in [(k,) for k in f.NAMES]:
            scores=f.choose(g,drop,.035)[3]
            self.assertTrue(all(scores[i]>=base.TAU[i] for i,k in enumerate(f.NAMES) if k not in drop))

    def test_exact_support_failure_and_estimand_change(self):
        beta=f.shifted_beta(1.)
        log=f.logging_draw(beta,12)
        raw=dict(f.stress_ope(log,self.pi,beta,'raw'))
        pr=dict(f.stress_ope(log,self.pi,beta,'projected04'))
        for k,v in raw.items():
            self.assertEqual(v['status'],'unidentified')
            self.assertLess(v['target_mass_retained'],1.)
            self.assertEqual(pr[k]['status'],'ok')
            self.assertAlmostEqual(pr[k]['terminal_ESS'],len(log.s))
            self.assertNotAlmostEqual(pr[k]['oracle_adjusted'],pr[k]['oracle_original'])

    def test_no_projection_when_all_actions_supported(self):
        beta=f.shifted_beta(0.)
        log=f.logging_draw(beta,15)
        raw=dict(f.stress_ope(log,self.pi,beta,'raw'))
        pro=dict(f.stress_ope(log,self.pi,beta,'projected04'))
        for k,v in raw.items():
            self.assertAlmostEqual(v['DR'],pro[k]['DR'])
            self.assertAlmostEqual(v['oracle_original'],v['oracle_adjusted'])

if __name__=='__main__':unittest.main()
