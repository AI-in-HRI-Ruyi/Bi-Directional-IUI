"""Controlled synthetic ablations and off-policy stress tests."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
import replicate as base

NAMES=('TC','TF','SC','SF')
STRENGTHS=(0.,.5,.85,.97,1.)
MODES=('raw','clipped20','projected04')

def candidate_grid(log):
    B,P,R=base.empirical(log,np.arange(len(log.s)))
    pt=base.teacher_response(log,np.arange(len(log.s)))
    mask=base.MASK&(B>=.04)
    beta=base.masked(B,mask)
    loop=np.array([[(strategy==min(intent,1-cap) and report) *
                    (pt[1+need] if need else 1-pt[1+need])
                    for strategy,report in base.ACTIONS] for intent,need,cap in base.STATES])
    grid=[]
    for f,b in itertools.product(np.linspace(0,1,21),repeat=2):
        pi=base.masked(base.policy(beta,f,b),mask)
        q=base.integrity(pi,pt)
        _,V=base.bellman(pi,P,R)
        occ=np.full(base.S,1/base.S); scale=0.
        for _ in range(base.H):
            scale+=np.sum(occ[:,None]*pi*loop)/base.H
            occ=np.einsum('s,sa,sav->v',occ,pi,P)
        kl=float(np.sum(pi*np.log(np.maximum(pi,1e-15)/np.maximum(beta,1e-15)))/base.S)
        grid.append((float(V[0].mean()-.008*kl),scale,pi,q,[float(f),float(b)]))
    return grid

def choose(grid, drops, scale_weight):
    keep=[i for i,n in enumerate(NAMES) if n not in drops]
    return max((g for g in grid if np.all(g[3][keep]>=base.TAU[keep])),
               key=lambda g:g[0]+scale_weight*g[1])

def default_beta():
    return base.masked(np.array([[.8 + .4*(strategy == min(intent,1-cap)) + .2*report
                                  for strategy,report in base.ACTIONS]
                                 for intent,need,cap in base.STATES]))

def shifted_beta(strength):
    beta=default_beta()
    dominant=np.zeros_like(beta)
    # Skew the logger towards always emitting thin evidence and following its default strategy.
    for i,(intent,_,cap) in enumerate(base.STATES):
        dominant[i,2*min(intent,1-cap)]=1
    return (1-strength)*beta+strength*dominant

def logging_draw(beta, seed, teachers=48):
    rng=np.random.default_rng(seed)
    groups=np.array(list(itertools.product(range(teachers),range(2),range(4),range(3))))[:,:3]
    n=len(groups)
    P,R=base.simulator()
    H=base.H
    s=np.zeros((n,H+1),int);a=np.zeros((n,H),int);rr=np.zeros((n,H));u=np.zeros_like(a)
    s[:,0]=rng.integers(base.S,size=n)
    au,tu,ru,uu=rng.random((4,n,H))
    time=np.column_stack([np.zeros(n),np.cumsum(rng.uniform(1,8,(n,H)),axis=1)])
    m=np.zeros_like(s,float); m[:,0]=rng.uniform(.15,.45,n)
    needs=np.asarray(base.STATES)[:,1]
    for t in range(H):
        ss=s[:,t]
        j=np.minimum(base.A-1,np.sum(au[:,t,None]>=np.cumsum(beta[ss],axis=-1),axis=1))
        a[:,t]=j
        s[:,t+1]=np.minimum(base.S-1,np.sum(tu[:,t,None]>=np.cumsum(P[ss,j],axis=-1),axis=1))
        rr[:,t]=R[ss,j]+.012*(ru[:,t]-.5)
        m[:,t+1]=m[:,t]+rr[:,t]
        u[:,t]=np.where(j%2==1,np.where(uu[:,t]<.87,needs[ss],1-needs[ss]),uu[:,t]<.5)
    assert np.all(beta[s[:,:-1],a]>0)
    return base.Logs(s,a,rr,u,time,m,groups)

def stress_ope(log, targets, beta, mode):
    H=base.H;t=np.arange(H)
    eligible=base.MASK&(beta>=.04) if mode=='projected04' else base.MASK&(beta>0.)
    for key,pi in targets.items():
        mass=float((pi*eligible).sum(-1).mean())
        if mode!='projected04' and np.any((pi>0)&~eligible):
            yield key,{'status':'unidentified','target_mass_retained':mass}
            continue
        adjusted=base.masked(pi,eligible)
        all_w=np.zeros((len(log.s),H)); dh=np.zeros(len(log.s)); fqe=np.zeros_like(dh)
        for fold in range(4):
            test=log.groups[:,0]%4==fold
            _,P_hat,R_hat=base.empirical(log,~test)
            s=log.s[test];a=log.a[test];ss=s[:,:-1]
            Q,V=base.bellman(adjusted,P_hat,R_hat)
            w=np.cumprod(adjusted[ss,a]/beta[ss,a],axis=1)
            if mode=='clipped20':
                w=np.minimum(w,20.)
            all_w[test]=w
            residual=log.reward[test]+base.GAMMA*V[t+1,s[:,1:]]-Q[t,ss,a]
            fqe[test]=V[0,s[:,0]]
            dh[test]=fqe[test]+np.sum(base.GAMMA**t*w*residual,axis=1)
        final=all_w[:,-1]; terminal_ess=float(final.sum()**2/max((final**2).sum(),1e-15))
        P,R=base.simulator()
        oracle=float(base.bellman(adjusted,P,R)[1][0,log.s[:,0]].mean())
        oracle_original=float(base.bellman(pi,P,R)[1][0,log.s[:,0]].mean())
        target_returns=np.sum(log.reward*base.GAMMA**t,axis=1)
        yield key,{'status':'ok','DR':float(dh.mean()),'FQE':float(fqe.mean()),
                   'WIS':float(np.average(target_returns,weights=final)) if final.sum()>0 else None,
                   'oracle_adjusted':oracle,'oracle_original':oracle_original,
                   'target_mass_retained':mass,'terminal_ESS':terminal_ess,
                   'max_terminal_weight':float(final.max())}

def ablations(seeds):
    drops=[(),*((k,) for k in NAMES),('TC','TF'),('SC','SF'),NAMES]
    out=[]
    for seed in seeds:
        train=base.generate(24,seed)
        grid=candidate_grid(train)
        test=logging_draw(default_beta(),seed+1)
        pt=base.teacher_response(test,np.arange(len(test.s)))
        P,R=base.simulator()
        for scale_weight in (.035,0.):
            for drop in drops:
                _,_,pi,train_integrity,params=choose(grid,drop,scale_weight)
                scores=base.integrity(pi,pt)
                aub,scale=base.rollout_metrics(pi,test,seed+2)
                out.append({'seed':seed,'scale_weight':scale_weight,'drop':list(drop),
                            'parameters':params,'integrity':dict(zip(NAMES,scores.tolist())),
                            'retained_train_gates_pass':bool(all(train_integrity[i]>=base.TAU[i]
                                                                  for i,k in enumerate(NAMES) if k not in drop)),
                            'any_removed_gate_failed_in_test':bool(any(scores[i]<base.TAU[i]
                                                                       for i,k in enumerate(NAMES) if k in drop)),
                            'oracle_learning':float(base.bellman(pi,P,R)[1][0,test.s[:,0]].mean()),
                            'simulated_AUBTC':float(aub.mean()),'valid_loops_per_attention':float(scale.mean())})
    return out

def stress(seeds):
    targets,_=base.fit_policies(base.generate(24,2681))
    targets={k:targets[k] for k in ('full','unconstrained')}
    out=[]
    for seed in seeds:
        for strength in STRENGTHS:
            beta=shifted_beta(strength)
            log=logging_draw(beta,seed)
            for mode in MODES:
                for k,row in stress_ope(log,targets,beta,mode):
                    out.append({'seed':seed,'strength':strength,'mode':mode,'policy':k,**row})
    return out

def summarize_abl(rows):
    out=[]
    for w,d in sorted({(r['scale_weight'],tuple(r['drop'])) for r in rows}):
        rs=[r for r in rows if r['scale_weight']==w and tuple(r['drop'])==d]
        default={r['seed']:r for r in rows if r['scale_weight']==w and not r['drop']}
        avg=lambda vals:float(np.mean(vals))
        out.append({'scale_weight':w,'drop':list(d),'n':len(rs),
                    'policy_changed':sum(r['parameters']!=default[r['seed']]['parameters'] for r in rs),
                    'removed_gate_failures':sum(r['any_removed_gate_failed_in_test'] for r in rs),
                    'oracle_learning_difference':avg([r['oracle_learning']-default[r['seed']]['oracle_learning'] for r in rs]),
                    'AUBTC_difference':avg([r['simulated_AUBTC']-default[r['seed']]['simulated_AUBTC'] for r in rs]),
                    'valid_loops_difference':avg([r['valid_loops_per_attention']-default[r['seed']]['valid_loops_per_attention'] for r in rs])})
    return out

def summarize_stress(rows):
    out=[]
    for st,m,p in sorted({(r['strength'],r['mode'],r['policy']) for r in rows}):
        rs=[r for r in rows if (r['strength'],r['mode'],r['policy'])==(st,m,p)]
        ok=[r for r in rs if r['status']=='ok']
        def median(xs):return float(np.median(xs)) if len(xs) else None
        errors={k:np.array([r[k]-r['oracle_adjusted'] for r in ok if r[k] is not None]) for k in ('DR','FQE','WIS')}
        out.append({'strength':st,'mode':m,'policy':p,'defined_runs':len(ok),'n':len(rs),
                    'median_mass':median([r['target_mass_retained'] for r in rs]),
                    'median_terminal_ESS':median([r['terminal_ESS'] for r in ok]),
                    'median_estimand_shift':median([r['oracle_adjusted']-r['oracle_original'] for r in ok]),
                    'estimators':{k:{'n':len(e),'mean_bias':float(e.mean()) if len(e) else None,
                                    'RMSE':float(np.sqrt(np.mean(e**2))) if len(e) else None} for k,e in errors.items()}})
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('experiments/followup_results.json'))
    p.add_argument('--replicates',type=int,default=24)
    args=p.parse_args()
    if args.replicates<2:p.error('replicates must be >=2')
    a=ablations(range(5000,5000+args.replicates)); s=stress(range(6000,6000+args.replicates))
    report={'synthetic_only':True,'ablation_rows':a,'stress_rows':s,
            'ablation_summary':summarize_abl(a),'stress_summary':summarize_stress(s)}
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
