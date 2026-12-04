"""Synthetic component-level policy search with independent evidence trace controls."""
import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import numpy as np

import replicate as base
from experiments import evidence_boundary as ev

NAMES=('TC','TF','SC','SF')
TAU=np.array([.75,.91,.72,.94])  # preset illustrative thresholds; separate from v1
RATES=(.35,.65,.95)
CANDS=np.array(list(product(RATES,repeat=4)))
ARMS={'full':(),**{f'without_{k}':(k,) for k in NAMES},'unconstrained':NAMES}
WORLDS={'resource_tradeoff':(1.,1.),'low_cost_all_controls':(.2,1.),
        'high_value_teacher_routing':(1.,5.)}

# The fixture emits evidence chains. Score those chains, rather than treating
# the four switches as score labels. Fifth switch is a stale-report fault.
PROFILES=list(product((False,True),repeat=5)) # responsive, verified, fresh, actual uptake, complete
LUT=np.array([[r[x] for x in (*NAMES,'S_to_M','M_to_U')]
              for f,b in [ev.fixture(*p) for p in PROFILES]
              for r in [ev.score(f,b)]])

def draws(seed,teachers):
    rng=np.random.default_rng(seed)
    # 2 classes per teacher; 4 students per class; 3 flows per student.
    groups=np.array(list(product(range(teachers),range(2),range(4),range(3))))[:,:3]
    n=len(groups)
    return {'groups':groups,'u':rng.random((5,n,base.H)),
            'teacher_attention':rng.uniform(-.04,.04,teachers)[groups[:,0],None],
            'noise':rng.uniform(-.008,.008,(n,base.H)),
            'mastery_start':rng.uniform(.15,.45,n),
            'time':np.column_stack([np.zeros(n),np.cumsum(rng.uniform(1,8,(n,base.H)),axis=1)])}

def rollouts(controls,bank,world,keep=False):
    cost_scale,routing_benefit_scale=WORLDS[world]
    gates=np.stack([bank['u'][0]<controls[0],
                    bank['u'][1]<controls[1],
                    bank['u'][2]<.98, # source event refresh is a shared fault process
                    bank['u'][3]<.12+.84*controls[2]+bank['teacher_attention'],
                    bank['u'][4]<controls[3]],axis=-1)
    # A fresh, actionable report can change the teacher's decision with a
    # separately generated probability. An unchanged report does not cause change.
    gates[...,3]&=gates[...,2]
    profile=np.sum(gates*np.array([16,8,4,2,1]),axis=-1)
    scores=LUT[profile]
    valid=(scores[...,:4]>=.90).all(axis=-1)
    n=len(profile)
    mastery=np.zeros((n,base.H+1));mastery[:,0]=bank['mastery_start']
    reward=np.empty_like(profile,dtype=float)
    # Separate outcome model: generic tasks give faster short-term progress.
    # A verified and routed report has costs and potential benefit from a
    # subsequent teacher action. This outcome model encodes hypotheses only.
    for t in range(base.H):
        r,verify,fresh,response,complete=gates[:,t,:].T
        practice=.047+.005*r+.004*verify+.004*routing_benefit_scale*response
        costs=cost_scale*(.012*r+.015*verify+.013*response+.010*complete)
        reward[:,t]=np.clip(practice-costs+bank['noise'][:,t]-.011*mastery[:,t],0.,1.-mastery[:,t])
        mastery[:,t+1]=mastery[:,t]+reward[:,t]
    out={'integrity':scores[...,:4].mean(axis=(0,1)),
         'S_to_M':scores[...,4].mean(),'M_to_U':scores[...,5].mean(),
         'discounted_learning':np.sum(reward*base.GAMMA**np.arange(base.H),axis=1),
         'AUBTC':base.aubtc(bank['time'],mastery),
         'valid_loops_per_round':valid.mean(axis=1)}
    if keep:out.update(profile=profile,scores=scores)
    return out

def audit_independence(bank):
    P=rollouts([.55,.55,.55,.55],bank,'resource_tradeoff',True)['scores']
    flat=(P[...,:4]>=.90).reshape(-1,4)
    codes=(flat*np.array([8,4,2,1])).sum(axis=1)
    counts=np.bincount(codes,minlength=16)
    return {'observed_profiles':int((counts>0).sum()),
            'profile_counts':{f'{i:04b}':int(x) for i,x in enumerate(counts)},
            'examined_rounds':len(flat)}

def fit(bank,world,weight):
    choices=[]
    for p in CANDS:
        r=rollouts(p,bank,world)
        objective=float(r['discounted_learning'].mean()+weight*r['valid_loops_per_round'].mean())
        choices.append((objective,p,r['integrity']))
    result={}
    for name,drop in ARMS.items():
        keep=[i for i,x in enumerate(NAMES) if x not in drop]
        result[name]=max((c for c in choices if np.all(c[2][keep]>=TAU[keep])),key=lambda c:c[0])
    return result

def row_seed(seed,world,weight,train,test):
    got=fit(train,world,weight);out=[]
    for arm,(_,p,train_q) in got.items():
        r=rollouts(p,test,world);q=dict(zip(NAMES,r['integrity'].tolist()))
        fails=[k for k,e in zip(NAMES,TAU) if q[k]<e]
        out.append({'seed':seed,'world':world,'scale_weight':weight,'arm':arm,'controls':p.tolist(),
                    'training_scores':dict(zip(NAMES,train_q.tolist())),
                    'heldout_scores':q,'heldout_failed_gates':fails,
                    'S_to_M':float(r['S_to_M']),'M_to_U':float(r['M_to_U']),
                    **{k:float(r[k].mean()) for k in ('discounted_learning','AUBTC','valid_loops_per_round')}})
    return out

def summarize(rows):
    out=[]
    rsrng=np.random.default_rng(2681)
    for world,weight in sorted({(r['world'],r['scale_weight']) for r in rows}):
        x=[r for r in rows if (r['world'],r['scale_weight'])==(world,weight)]
        orig={r['seed']:r for r in x if r['arm']=='full'}
        for name,drop in ARMS.items():
            got=[r for r in x if r['arm']==name]; n=len(got)
            bidx=rsrng.integers(n,size=(1999,n))
            delta={k:np.array([r[k]-orig[r['seed']][k] for r in got])
                   for k in ('discounted_learning','AUBTC','valid_loops_per_round')}
            out.append({'world':world,'scale_weight':weight,'arm':name,'replicates':n,
                        'changed_policy':sum(r['controls']!=orig[r['seed']]['controls'] for r in got),
                        'any_removed_gate_failed':sum(bool(set(drop)&set(r['heldout_failed_gates'])) for r in got),
                        'any_retained_gate_failed':sum(bool(set(r['heldout_failed_gates'])-set(drop)) for r in got),
                        'mean_heldout_scores':{k:float(np.mean([r['heldout_scores'][k] for r in got])) for k in NAMES},
                        'delta_ablated_minus_full':{k:{'mean':float(d.mean()),
                                                      'paired_seed_CI95':np.quantile(d[bidx].mean(1),[.025,.975]).tolist()}
                                                  for k,d in delta.items()}})
    return out

def run(n):
    rows=[];audits=[]
    for seed in range(n):
        train=draws(10000+seed,24);test=draws(20000+seed,48)
        audits.append(audit_independence(test))
        for world,weight in [('resource_tradeoff',0.),('resource_tradeoff',.03),
                             ('low_cost_all_controls',.03),('high_value_teacher_routing',.03)]:
            rows.extend(row_seed(seed,world,weight,train,test))
    return {'scope':'synthetic-only direct simulator rollouts; no OPE or original data',
            'train_flows_per_seed':576,'test_flows_per_seed':1152,'rounds_per_flow':base.H,
            'replicates':n,'thresholds':dict(zip(NAMES,TAU.tolist())),'controls':list(RATES),
            'independence_audit':audits,'summary':summarize(rows),'per_seed':rows,
            'example_paired_trace':{'teacher_intent_change':asdict(ev.fixture(True,False,True,True,True)[0][1]),
                                    'student_evidence_change':asdict(ev.fixture(True,True,True,False,True)[1][1])}}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--replicates',type=int,default=24)
    p.add_argument('--out',type=Path,default=Path('experiments/trajectory_ablation_results.json'))
    p.add_argument('--summary-only',action='store_true')
    a=p.parse_args()
    if a.replicates<2:p.error('replicates must be >=2')
    result=run(a.replicates)
    if a.summary_only:result.pop('per_seed')
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
