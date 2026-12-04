import unittest
import numpy as np
import replicate as r

class SyntheticVerification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=r.generate(24,2681)
        cls.test=r.generate(48,2682)
        cls.report=r.run(2681,99)

    def test_generated_logs_shape_legal_reproducible(self):
        a,b=self.train,r.generate(24,2681)
        self.assertEqual(a.s.shape,(576,5))
        self.assertTrue(np.all(r.MASK[a.s[:,:-1],a.a]))
        np.testing.assert_array_equal(a.a,b.a)
        np.testing.assert_array_equal(a.mastery,b.mastery)
        np.testing.assert_allclose(np.diff(a.mastery),a.reward)

    def test_aubtc_analytic_and_time_unit_invariance(self):
        self.assertAlmostEqual(float(r.aubtc([0,1,4],[.2,.6,1.])),.7)
        self.assertAlmostEqual(float(r.aubtc([5,65,245],[.2,.6,1.])),.7)
        self.assertAlmostEqual(float(r.aubtc([0,1,4],[.5,.5,.5])),.5)

    def test_aubtc_rejects_bad_input(self):
        for t,m in [([0,0],[0,1]),([1,0],[0,1]),([0,1],[0,1.2]),([0,1],[0,np.nan]),([0,1],[1])]:
            with self.subTest(t=t,m=m), self.assertRaises(ValueError):
                r.aubtc(t,m)

    def test_all_four_thresholds_are_required(self):
        self.assertTrue(r.preserved(r.TAU))
        for i in range(4):
            scores=np.ones(4);scores[i]=r.TAU[i]-.01
            self.assertFalse(r.preserved(scores))

    def test_nuisance_penalty_and_backward_bottleneck(self):
        np.testing.assert_allclose(r.selective_contingency([.7,.1],[.2,.4]),[.5,0])
        beta,_,_=r.empirical(self.train,np.arange(len(self.train.s)))
        q=r.integrity(r.policy(beta,1,1),np.array([.5,.5,.5]))
        self.assertEqual(q[2],0.)      # informative message, no change in teacher decision
        self.assertGreater(q[3],.95)  # message fidelity alone cannot rescue contingency

    def test_known_bellman_value_and_exact_dr_residual(self):
        B,_,_=r.empirical(self.train,np.arange(len(self.train.s)))
        P=np.broadcast_to(np.eye(r.S)[:,None,:],(r.S,r.A,r.S))
        R=np.full((r.S,r.A),.1)
        ss=self.train.s[:,:1].repeat(r.H+1,axis=1)
        reward=np.full_like(self.train.a,.1,dtype=float)
        dr,fqe,w,g=r.estimate(B,B,P,R,ss,np.tile(np.where([r.STATES[i][2] for i in ss[:,0]],0,1)[:,None],(1,r.H)),reward)
        np.testing.assert_allclose(w,1.)
        for v in [dr,fqe,g]:
            np.testing.assert_allclose(v,.1*sum(r.GAMMA**np.arange(r.H)))

    def test_zero_support_refused_and_projection_reports_loss(self):
        B, P,R=r.empirical(self.train,np.arange(len(self.train.s)))
        bad=B.copy();bad[0,0]=0.;bad/=bad.sum(1,keepdims=True)
        with self.assertRaisesRegex(ValueError,'positivity'):
            r.estimate(B,bad,P,R,self.train.s,self.train.a,self.train.reward)
        proj,cov=r.common_project({'x':B},bad)
        self.assertEqual(proj['x'][0,0],0)
        self.assertLess(cov['x'],1.)

    def test_matched_compare_and_oracle(self):
        fit=self.report['policies']
        self.assertTrue(fit['full']['preserved'])
        self.assertFalse(fit['unconstrained']['preserved'])
        for x in fit.values():
            self.assertLess(abs(x['DR']-x['oracle_learning']),.008)
            self.assertTrue(all(0<i<=1152+1e-8 for i in x['ESS_by_step']))
        self.assertTrue(fit['unconstrained']['terminal_ESS_below_illustrative_10pct'])
        self.assertLess(self.report['learning_full_minus_unconstrained']['difference'],0)

    def test_pairing_uses_identical_resample(self):
        x=np.linspace(0,1,len(self.test.s))
        ci=r.paired_ci((x+.1)-x,self.test.groups,49)
        np.testing.assert_allclose(ci['CI95'],[.1,.1])

if __name__=='__main__':
    unittest.main()
