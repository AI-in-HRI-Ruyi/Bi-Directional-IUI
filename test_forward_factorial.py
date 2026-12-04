import unittest
import numpy as np
from experiments import forward_factorial as f

class ForwardFactorialTests(unittest.TestCase):
    def test_manipulations_are_separate_and_backward_held_fixed(self):
        data,q=f.generate(2681,6,.18)
        self.assertEqual(data.shape,(6,2,4,3,4,2))
        for (c,p),r in zip(f.CELLS,q):
            self.assertEqual(r['TC'],c)
            self.assertEqual(r['TF']>=.9,bool(p))
            self.assertEqual((r['SC'],r['SF']),(1,1))

    def test_paired_common_draw_recovers_constant_interaction(self):
        data=np.broadcast_to(np.array([[2],[3],[4],[9]]),(5,2,4,3,4,1))
        r=f.analyze(data,29,70)
        np.testing.assert_allclose(np.array(r['paired_CI95'])[:,2,0],[4,4])

    def test_planted_vs_additive_negative_control(self):
        r=f.run(draws=499)
        ci=np.asarray(r['scenarios']['planted_interaction']['paired_CI95'])
        null=np.asarray(r['scenarios']['additive_null']['paired_CI95'])
        self.assertGreater(ci[0,2,0],0.)
        self.assertLessEqual(null[0,2,0],0.)
        self.assertGreaterEqual(null[1,2,0],0.)

if __name__=='__main__':unittest.main()
