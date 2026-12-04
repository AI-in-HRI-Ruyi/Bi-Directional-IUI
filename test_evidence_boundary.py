import unittest
from dataclasses import replace
from experiments import evidence_boundary as e

class EvidenceBoundaryTests(unittest.TestCase):
    def test_all_16_profiles_have_expected_outcomes(self):
        r=e.diagnostics()
        self.assertEqual(len(r['joint_profile_cases']),16)
        self.assertEqual(r['profiles_matching'],16)

    def test_teacher_intent_paraphrase_penalizes_spurious_response(self):
        f,b=e.fixture(True,True,True,True,True)
        self.assertEqual(e.score(f,b)['TC'],1)
        f=(f[0],f[1],replace(f[2],action=replace(f[2].action,planned_operation='verify')))
        self.assertEqual(e.score(f,b)['TC'],0)

    def test_hard_boundary_breaks_only_forward_fidelity_here(self):
        f,b=e.fixture(True,True,True,True,True)
        f=(replace(f[0],action=replace(f[0].action,observed_help=2)),*f[1:])
        r=e.score(f,b)
        self.assertEqual((r['TC'],r['TF'],r['SC'],r['SF']),(1,0,1,1))

    def test_both_backward_links_required_and_missing_stays_unobserved(self):
        r=e.diagnostics()
        self.assertEqual(r['broken_evidence_to_message']['S_to_M'],0)
        self.assertEqual(r['broken_evidence_to_message']['SC'],0)
        self.assertEqual(r['unobserved_teacher_action']['S_to_M'],1)
        self.assertIsNone(r['unobserved_teacher_action']['SC'])

    def test_provenance_and_observation_inference_separation(self):
        f,b=e.fixture(True,True,True,True,True)
        o=b[1].observation
        m=b[1].report
        for amended in [replace(m.claims[0],source='different-session'),
                        replace(m.claims[0],kind='inference')]:
            self.assertEqual(e.sf(o,replace(m,claims=(amended,*m.claims[1:]))),.75)
        self.assertEqual(e.sf(o,replace(m,observation_ref='different-session')),0)

    def test_unlinked_teacher_decision_is_rejected(self):
        f,b=e.fixture(True,True,True,True,True)
        bad=replace(b[1],decision=replace(b[1].decision,report_ref='not-shown'))
        with self.assertRaisesRegex(ValueError,'not linked'):
            e.score(f,(b[0],bad,b[2]))

if __name__=='__main__':unittest.main()
