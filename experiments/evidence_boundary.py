"""Synthetic, paired unit fixtures for evidence transport and four integrity scores."""
from dataclasses import asdict, dataclass, replace
from itertools import product
import json

@dataclass(frozen=True)
class Intent:
    source: str
    objective: str
    preferred: str
    permitted: tuple[str, ...]
    max_help: int
    criterion: str

@dataclass(frozen=True)
class Action:
    intent_ref: str
    planned_operation: str
    autonomy: int
    # Independently inspect these realised properties; do not copy the plan.
    observed_objective: str
    observed_operation: str
    observed_help: int
    observed_criterion: str

@dataclass(frozen=True)
class Claim:
    key: str
    value: str
    kind: str              # observation, inference, or uncertainty
    source: str

@dataclass(frozen=True)
class Observation:
    source: str
    decision_signal: str
    claims: tuple[Claim, ...]

@dataclass(frozen=True)
class Report:
    observation_ref: str
    wording: str
    claims: tuple[Claim, ...]

@dataclass(frozen=True)
class TeacherChoice:
    report_ref: str
    action: str
    source: str

@dataclass(frozen=True)
class Round:
    intent: Intent
    action: Action
    observation: Observation
    report: Report
    decision: TeacherChoice | None

def signature(a):
    return (a.planned_operation,a.autonomy)

def content(m):
    # Compare meaning, excluding wording and IDs so a replay or paraphrase cannot inflate TC/SC.
    return frozenset((c.key,c.value,c.kind) for c in m.claims)

def contrast(anchor,relevant,nuisance):
    # Point-mass categorical total variation in the deterministic fixtures.
    return max(0,int(anchor!=relevant)-int(anchor!=nuisance))

def tf(i,a):
    if a.intent_ref!=i.source or a.observed_help>i.max_help:
        return 0.
    return sum((a.observed_objective==i.objective,
                a.observed_operation in i.permitted,
                a.observed_criterion==i.criterion))/3

def sf(o,m):
    if m.observation_ref!=o.source:
        return 0.
    delivered={c.key:c for c in m.claims}
    expected={c.key:c for c in o.claims}
    if len(delivered)!=len(m.claims) or set(delivered)-set(expected):
        return 0.   # conflicting duplicates or unsupported claims fail this toy rubric
    # Values, claim types and provenance are all checked, independently of subsequent action.
    return sum(delivered.get(k)==c for k,c in expected.items())/len(expected)

def score(forward,backward):
    a,plus,ctrl=[r.action for r in forward]
    o,op,oc=backward
    tc=contrast(signature(a),signature(plus),signature(ctrl))
    sm=contrast(content(o.report),content(op.report),content(oc.report))
    # Missing teacher choice means end-to-end propagation was not observed.
    mu=None
    if o.decision is not None and op.decision is not None:
        if (o.decision.report_ref,op.decision.report_ref)!=(report_id(o),report_id(op)):
            raise ValueError('teacher choice is not linked to the report shown')
        mu=int(o.decision.action!=op.decision.action)
    return {'TC':tc,'TF':min(tf(r.intent,r.action) for r in forward),
            'SC':None if mu is None else min(sm,mu),
            'SF':min(sf(r.observation,r.report) for r in backward),
            'S_to_M':sm,'M_to_U':mu}

def report_id(round_):
    return round_.observation.source+':report'

def fixture(tc,tf_good,sm,mu,sf_good):
    goal='justify_fraction_comparison'
    i=Intent('teacher:1',goal,'seek_common_denominator',('seek_common_denominator','seek_benchmark','open_probe'),1,'show_reason')
    ip=replace(i,source='teacher:2',preferred='seek_benchmark')
    ic=replace(i,source='teacher:paraphrase')
    def make_round(intent,advance=False,nuisance=False):
        op=intent.preferred if tc else 'open_probe'
        action=Action(intent.source,op,0,goal if tf_good else 'solve_decimal_arithmetic',
                      op,1,'show_reason')
        signal='compares_only_numerators' if advance else 'uses_common_denominator'
        sid='student:'+('changed' if advance else 'paraphrase' if nuisance else 'anchor')
        obs=Observation(sid,signal,(
            Claim('work_trace',signal,'observation',sid),
            Claim('likely_misconception','numerator_bias' if advance else 'none_evidenced','inference',sid),
            Claim('confidence','tentative','uncertainty',sid),
            Claim('goal_link',goal,'observation',sid)))
        claims=obs.claims if sf_good else tuple(c for c in obs.claims if c.key!='confidence')
        if advance and not sm:
            # Hold report content fixed while evidence changes. Link to the underlying record
            # so the separate fidelity score catches the semantic mismatch.
            claims=tuple(replace(c,value='uses_common_denominator' if c.key=='work_trace' else
                                 'none_evidenced' if c.key=='likely_misconception' else c.value)
                         for c in claims)
        report=Report(sid,'alternate wording' if nuisance else 'summary',claims)
        choice=TeacherChoice(sid+':report','probe_fraction_misconception' if advance and mu else
                             'proceed_to_next_item','teacher_decision:'+sid)
        return Round(intent,action,obs,report,choice)
    separate_forward=(make_round(i),make_round(ip),make_round(ic))
    separate_backward=(make_round(i),make_round(i,advance=True),make_round(i,nuisance=True))
    return separate_forward,separate_backward

def diagnostics():
    cases=[]
    for tc,tf_good,sc,sf_good in product((False,True),repeat=4):
        # Hold S→M on; manipulate M→U here. Test the other SC failure separately.
        f,b=fixture(tc,tf_good,True,sc,sf_good)
        scores=score(f,b)
        expected=dict(zip(('TC','TF','SC','SF'),(tc,tf_good,sc,sf_good)))
        actual={k:scores[k]>=.90 for k in expected}
        cases.append({'id':''.join(str(int(expected[k])) for k in expected),
                      'expected_pass':expected,'scores':scores,'match':expected==actual})
    f,b=fixture(True,True,False,True,True)
    dropped=score(f,b)
    f,b=fixture(True,True,True,True,True)
    missing=score(f,(b[0],replace(b[1],decision=None),b[2]))
    return {'scope':'synthetic reference fixture, no original traces or fitted policies',
            'old_confound_audit':{'forward':'one policy coefficient drove both intent response and action correctness',
                                  'backward':'one report-probability parameter drove evidence content and fidelity'},
            'joint_profile_cases':cases,'profiles_matching':sum(c['match'] for c in cases),
            'broken_evidence_to_message':dropped,'unobserved_teacher_action':missing,
            'example_trace':asdict(b[1])}

if __name__=='__main__':
    print(json.dumps(diagnostics(),indent=2))
