"""Audits which evidence report version was shown before a teacher's decision."""
from dataclasses import dataclass
from experiments.evidence_boundary import Report, content, contrast

@dataclass(frozen=True)
class VersionedReport:
    id: str
    report: Report

@dataclass(frozen=True)
class Presentation:
    id: str
    sequence: int
    report_id: str
    teacher_id: str
    session_id: str

@dataclass(frozen=True)
class Decision:
    sequence: int
    presentation_id: str
    report_id: str
    teacher_id: str
    session_id: str
    observation_id: str
    action: str

def observed_report(reports, presentations, decision):
    """Resolve to the last shown version of this evidence before the decision."""
    if len({r.id for r in reports})!=len(reports):
        raise ValueError('report IDs must be unique')
    if len({p.id for p in presentations})!=len(presentations):
        raise ValueError('presentation IDs must be unique')
    lookup={r.id:r for r in reports}
    eligible=[]
    for p in presentations:
        if (p.teacher_id,p.session_id)!=(decision.teacher_id,decision.session_id):
            continue
        if p.sequence>=decision.sequence:
            continue
        if p.report_id not in lookup:
            raise ValueError('shown report ID is unknown')
        if lookup[p.report_id].report.observation_ref==decision.observation_id:
            eligible.append(p)
    if not eligible:raise ValueError('no prior presentation in this decision context')
    order=[p.sequence for p in eligible]
    if len(set(order))!=len(order):
        raise ValueError('presentation order is ambiguous')
    actual=max(eligible,key=lambda p:p.sequence)
    if (actual.id,actual.report_id)!=(decision.presentation_id,decision.report_id):
        raise ValueError('decision does not reference the latest actual presentation')
    return lookup[actual.report_id]

def audit_report_to_choice(anchor,changed,paraphrase):
    """Each arm is a (reports, presentation events, choice) fixture."""
    items=(anchor,changed,paraphrase)
    resolved=[observed_report(*arm) if arm[2] is not None else None for arm in items]
    if any(r is None for r in resolved):
        return {'M_to_U':None,'paraphrase_stable':None}
    a,b,c=[content(r.report) for r in resolved]
    if a==b:raise ValueError('content intervention must change structured evidence')
    if a!=c:raise ValueError('paraphrase intervention must preserve structured evidence')
    ua,ub,uc=[arm[2].action for arm in items]
    return {'M_to_U':contrast(ua,ub,uc),'paraphrase_stable':ua==uc}
