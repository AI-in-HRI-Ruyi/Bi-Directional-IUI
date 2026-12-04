from dataclasses import replace
import unittest
from experiments import evidence_boundary as e
from experiments import versioned_report as v

class VersionedReportTest(unittest.TestCase):
    def setUp(self):
        _,rounds=e.fixture(True,True,True,True,True)
        self.arms=[]
        for i,r in enumerate(rounds):
            report=v.VersionedReport(f'report-{i}',r.report)
            shown=v.Presentation(f'show-{i}',10,report.id,'teacher','session')
            d=v.Decision(20,shown.id,report.id,'teacher','session',r.observation.source,r.decision.action)
            self.arms.append(([report],[shown],d))

    def test_exact_version_shown_even_when_observation_same(self):
        reports,shown,d=self.arms[0]
        newer=v.VersionedReport('new',replace(reports[0].report,wording='corrected'))
        shown2=v.Presentation('shown-new',12,newer.id,'teacher','session')
        with self.assertRaisesRegex(ValueError,'latest actual'):
            v.observed_report([*reports,newer],[*shown,shown2],d)
        self.assertEqual(v.observed_report([*reports,newer],[*shown,shown2],
                          replace(d,presentation_id=shown2.id,report_id=newer.id)),newer)

    def test_generated_but_unshown_new_version_does_not_replace_shown(self):
        reports,shown,d=self.arms[0]
        self.assertEqual(v.observed_report([*reports,replace(reports[0],id='unshown')],shown,d),reports[0])

    def test_future_show_cannot_be_used(self):
        reports,shown,d=self.arms[0]
        with self.assertRaisesRegex(ValueError,'no prior'):
            v.observed_report(reports,[replace(shown[0],sequence=21)],d)

    def test_wording_only_action_change_does_not_count(self):
        self.assertEqual(v.audit_report_to_choice(*self.arms),{'M_to_U':1,'paraphrase_stable':True})
        r,p,d=self.arms[2]
        self.assertEqual(v.audit_report_to_choice(*self.arms[:2],(r,p,replace(d,action='switch'))),
                         {'M_to_U':0,'paraphrase_stable':False})

    def test_missing_teacher_choice_stays_unknown(self):
        r,p,d=self.arms[2]
        self.assertIsNone(v.audit_report_to_choice(*self.arms[:2],(r,p,None))['M_to_U'])

if __name__=='__main__':unittest.main()
