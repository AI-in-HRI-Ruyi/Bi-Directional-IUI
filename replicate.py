"""Synthetic-only reference implementation; no original study data."""
from dataclasses import dataclass
import argparse
import itertools
import json
from pathlib import Path
import numpy as np

STATES = list(itertools.product(range(2), repeat=3))  # intent, learner need, low-assistance cap
ACTIONS = list(itertools.product(range(2), repeat=2))  # (hint/0 or explain/1, thin/0 or complete/1)
S, A = len(STATES), len(ACTIONS)
H, GAMMA = 4, .95
MASK = np.array([[not (cap and strategy) for strategy, _ in ACTIONS] for _, _, cap in STATES])
TAU = np.array([.6, .88, .55, .86])  # illustrative; not fitted to published numbers
METRICS = ('teacher_to_ai_contingency', 'teacher_to_ai_fidelity',
           'student_to_teacher_contingency', 'student_to_teacher_fidelity')

@dataclass
class Logs:
    s: np.ndarray      # N x (H+1)
    a: np.ndarray      # N x H
    reward: np.ndarray
    teacher_action: np.ndarray
    time: np.ndarray
    mastery: np.ndarray
    groups: np.ndarray # teacher, class-course, student-course

def masked(p, mask=MASK):
    p = np.where(mask, p, 0.)
    z = p.sum(-1, keepdims=True)
    if np.any(z == 0):
        raise ValueError('A state has no supported legal action')
    return p / z

def simulator():
    P = np.zeros((S, A, S))
    R = np.zeros((S, A))
    for s, (intent, need, cap) in enumerate(STATES):
        for a, (strategy, report) in enumerate(ACTIONS):
            # A competing local objective: an explanation can produce a higher immediate gain.
            R[s,a] = .019 + .020*strategy + .011*(strategy == need) + .002*report
            for ns, (ni, nn, nc) in enumerate(STATES):
                correct = .30 + .34*(strategy == need) + .08*report
                P[s,a,ns] = (.67 if ni == intent else .33)*(.66 if nc == cap else .34)*(
                    correct if nn == 0 else 1-correct)
    return P, R

def generate(n_teachers, seed):
    rng = np.random.default_rng(seed)
    P, R = simulator()
    # Hierarchy: 2 classes × 4 students × 3 flows per teacher.
    groups = np.array(list(itertools.product(range(n_teachers), range(2), range(4), range(3))))[:,:3]
    n = len(groups)
    B = masked(np.array([[.8 + .4*(strategy == min(intent,1-cap)) + .2*report
                          for strategy,report in ACTIONS] for intent,need,cap in STATES]))
    s = np.zeros((n,H+1),int); a = np.zeros((n,H),int); u = np.zeros_like(a)
    reward = np.zeros_like(a,float)
    s[:,0] = rng.integers(S,size=n)
    time = np.column_stack([np.zeros(n),np.cumsum(rng.uniform(1,8,(n,H)),axis=1)])
    mastery = np.zeros((n,H+1)); mastery[:,0] = rng.uniform(.15,.45,n)
    for i in range(n):
        for t in range(H):
            x=s[i,t]; j=rng.choice(A,p=B[x]); a[i,t]=j
            s[i,t+1]=rng.choice(S,p=P[x,j])
            reward[i,t]=R[x,j]+rng.uniform(-.006,.006)
            mastery[i,t+1]=mastery[i,t]+reward[i,t]
            need=STATES[x][1]; report=ACTIONS[j][1]
            u[i,t] = need if report and rng.random()<.87 else (1-need if report else int(rng.random()<.5))
    return Logs(s,a,reward,u,time,mastery,groups)

def aubtc(time, mastery):
    t, m = np.asarray(time,float),np.asarray(mastery,float)
    if t.shape!=m.shape or t.ndim<1 or t.shape[-1]<2 or not np.all(np.isfinite(t)) or not np.all(np.isfinite(m)):
        raise ValueError('finite, aligned trajectories with >=2 points required')
    dt=np.diff(t,axis=-1)
    if np.any(dt<=0) or np.any((m<0)|(m>1)):
        raise ValueError('active timestamps must strictly increase; mastery must be in [0,1]')
    return np.sum(dt*(m[...,1:]+m[...,:-1])*.5,axis=-1)/(t[...,-1]-t[...,0])

def empirical(log, rows):
    s=log.s[rows,:-1].ravel(); ns=log.s[rows,1:].ravel(); a=log.a[rows].ravel()
    count=np.zeros((S,A)); tcount=np.zeros((S,A,S)); rsum=np.zeros((S,A))
    np.add.at(count,(s,a),1); np.add.at(tcount,(s,a,ns),1)
    np.add.at(rsum,(s,a),log.reward[rows].ravel())
    # No pseudocount turns an unseen action into supported evidence.
    if np.any(count.sum(axis=1)==0):
        raise ValueError('unseen state in training fold')
    raw=count/count.sum(1,keepdims=True)
    P=(tcount+.5)/(count[...,None]+.5*S)
    R=rsum/np.maximum(1,count)
    return raw,P,R

def teacher_response(log, rows):
    # p(teacher_action=1 | structured message): three categories: thin/full-need0/full-need1
    a=log.a[rows].ravel(); need=np.array([x[1] for x in STATES])[log.s[rows,:-1].ravel()]
    msg=np.where(a%2==1,1+need,0)
    counts=np.bincount(msg,minlength=3)
    return (np.bincount(msg,weights=log.teacher_action[rows].ravel(),minlength=3)+1)/(counts+2)

def policy(B, forward, back, explore=.02):
    p=np.zeros_like(B)
    for s,(intent,need,cap) in enumerate(STATES):
        ps=forward*min(intent,1-cap)+(1-forward)*(1-cap)
        for a,(strategy,report) in enumerate(ACTIONS):
            p[s,a]=(ps if strategy else 1-ps)*(back if report else 1-back)
    return masked((1-explore)*p+explore*B)

def selective_contingency(relevant_tv, nuisance_tv):
    return np.maximum(0., np.asarray(relevant_tv)-np.asarray(nuisance_tv))

def integrity(pi, p_teacher):
    # Surface-only variants map to identical structured states in this harness.
    forward_dist=pi[:,[2,3]].sum(1)
    report_dist=pi[:,[1,3]].sum(1)
    tc=[]; tf=[]; sm=[]; mu=[]; sf=[]
    for s,(intent,need,cap) in enumerate(STATES):
        pair_int=STATES.index((1-intent,need,cap))
        pair_need=STATES.index((intent,1-need,cap))
        if not cap: # intent changes that actually allow a different legal strategy
            tc.append(selective_contingency(abs(forward_dist[s]-forward_dist[pair_int]),0.))
        tf.append(forward_dist[s] if min(intent,1-cap) else 1-forward_dist[s])
        # TV over {thin, report-need0, report-need1}; matched wording control is 0.
        sm.append(selective_contingency(max(report_dist[s],report_dist[pair_need]),0.))
        avg1=(1-report_dist[s])*p_teacher[0]+report_dist[s]*p_teacher[1+need]
        avg2=(1-report_dist[pair_need])*p_teacher[0]+report_dist[pair_need]*p_teacher[2-need]
        mu.append(abs(avg1-avg2))
        # Toy rubric: one point each for retaining observation, inference label,
        # uncertainty and decision-relevant evidence; thin retains observation only.
        sf.append(.25 + .75*report_dist[s])
    return np.array([np.mean(tc),np.mean(tf),min(np.mean(sm),np.mean(mu)),np.mean(sf)])

def preserved(q, tau=TAU):
    return bool(np.all(np.asarray(q)>=tau))

def bellman(pi,P,R):
    V=np.zeros((H+1,S)); Q=np.zeros((H,S,A))
    for t in reversed(range(H)):
        Q[t]=R+GAMMA*np.einsum('sav,v->sa',P,V[t+1])
        V[t]=(pi*Q[t]).sum(-1)
    return Q,V

def fit_policies(log):
    rows=np.arange(len(log.s)); B,P,R=empirical(log,rows); pt=teacher_response(log,rows)
    feasible = MASK & (B>=.04)
    Bc=masked(B,feasible)
    valid_loop=np.array([[int(strategy==min(intent,1-cap) and report) *
                          (pt[1+need] if need else 1-pt[1+need])
                          for strategy,report in ACTIONS] for intent,need,cap in STATES])
    # At fixed H and unit attention/step, counting valid loops/H is additive.
    # Keep scale undiscounted while the learning component uses gamma.
    grid=[]
    for f,b in itertools.product(np.linspace(0,1,21),repeat=2):
        pi=masked(policy(Bc,f,b),feasible)
        q=integrity(pi,pt)
        _,V=bellman(pi,P,R)
        occ=np.full(S,1/S); scale=0.
        for _ in range(H):
            scale+=np.sum(occ[:,None]*pi*valid_loop)/H
            occ=np.einsum('s,sa,sav->v',occ,pi,P)
        kl=float(np.sum(pi*np.log(np.maximum(pi,1e-15)/np.maximum(Bc,1e-15)))/S)
        grid.append((float(V[0].mean()+.035*scale-.008*kl),f,b,pi,q))
    uncon=max(grid,key=lambda x:x[0])
    constrained=max((g for g in grid if preserved(g[4])),key=lambda x:x[0])
    return {'bc':Bc,'unconstrained':uncon[3],'full':constrained[3]}, {
        'full_grid_parameters':[float(constrained[1]),float(constrained[2])],
        'unconstrained_grid_parameters':[float(uncon[1]),float(uncon[2])],
        'full_train_integrity':dict(zip(METRICS,constrained[4].tolist()))}

def common_project(policies,beta,threshold=.04):
    legal=MASK&(beta>=threshold)
    projected={k:masked(p,legal) for k,p in policies.items()}
    coverage={k:float(np.mean(np.sum(p*legal,axis=-1))) for k,p in policies.items()}
    return projected,coverage

def estimate(pi, beta, P, R, s, a, reward):
    Q,V=bellman(pi,P,R)
    ss=s[:,:-1]
    denom=beta[ss,a]
    if np.any(denom<=0) or np.any((pi>0)&(beta<=0)):
        raise ValueError('positivity violation: evaluate common support or stop')
    w=np.cumprod(pi[ss,a]/denom,axis=1)
    t=np.arange(H)
    residual=reward+GAMMA*V[t+1,s[:,1:]]-Q[t,ss,a]
    dr=V[0,s[:,0]]+np.sum(GAMMA**t*w*residual,axis=1)
    return dr,V[0,s[:,0]],w,np.sum(reward*GAMMA**t,axis=1)

def cross_fit(log, policies, folds=4):
    n=len(log.s)
    out={k:{'dr':np.zeros(n),'fqe':np.zeros(n),'weights':np.zeros((n,H)),'g':np.zeros(n),
            'coverage':[]} for k in policies}
    for fold in range(folds):
        test=log.groups[:,0]%folds==fold
        beta,P,R=empirical(log,~test)
        projected,coverage=common_project(policies,beta)
        for k,pi in projected.items():
            o=out[k]
            result=estimate(pi,beta,P,R,log.s[test],log.a[test],log.reward[test])
            for field,value in zip(('dr','fqe','weights','g'),result):
                o[field][test]=value
            o['coverage'].append(coverage[k])
    return out

def hier_draw(groups,rng):
    ids=[]
    teachers=np.unique(groups[:,0])
    for teach in rng.choice(teachers,size=len(teachers),replace=True):
        tid=np.flatnonzero(groups[:,0]==teach); classes=np.unique(groups[tid,1])
        for cc in rng.choice(classes,size=len(classes),replace=True):
            cid=tid[groups[tid,1]==cc]; students=np.unique(groups[cid,2])
            for st in rng.choice(students,size=len(students),replace=True):
                ids.extend(cid[groups[cid,2]==st])
    return np.asarray(ids)

def paired_ci(delta,groups,draws=399,seed=42):
    rng=np.random.default_rng(seed)
    vals=[np.mean(delta[hier_draw(groups,rng)]) for _ in range(draws)]
    return {'difference':float(np.mean(delta)),'CI95':np.quantile(vals,[.025,.975]).tolist()}

def rollout_metrics(pi, test, seed):
    # Common random numbers and the same initial state/mastery, across policies.
    rng=np.random.default_rng(seed)
    P,R=simulator()
    actions,transitions,rewards,responses=rng.random((4,len(test.s),H))
    mastery=test.mastery.copy(); s=test.s[:,0].copy()
    valid=np.zeros(len(s),int)
    for t in range(H):
        a=np.minimum(A-1,np.sum(actions[:,t,None]>np.cumsum(pi[s],axis=1),axis=1))
        intent,need,cap=np.asarray(STATES)[s].T
        strategy,report=np.asarray(ACTIONS)[a].T
        valid+=(strategy==np.minimum(intent,1-cap))&(report==1)&(responses[:,t]<.87)
        mastery[:,t+1]=mastery[:,t]+R[s,a]+.012*(rewards[:,t]-.5)
        s=np.minimum(S-1,np.sum(transitions[:,t,None]>np.cumsum(P[s,a],axis=1),axis=1))
    return aubtc(test.time,mastery),valid/H

def run(seed,draws):
    train=generate(24,seed)
    test=generate(48,seed+1)
    policies,metadata=fit_policies(train)
    vals=cross_fit(test,policies)
    # Audit with independently generated teacher responses on held-out groups.
    pts=[teacher_response(test,test.groups[:,0]%4!=f) for f in range(4)]
    P,R=simulator()
    result={'scope':'synthetic-only; parameters and observations created for software verification',
            'seed':seed,'train_flows':len(train.s),'test_flows':len(test.s),
            'nuisance_folds':4,'bootstrap_draws':draws,'illustrative_thresholds':dict(zip(METRICS,TAU.tolist())),
            'logged_AUBTC_mean':float(np.mean(aubtc(test.time,test.mastery))),
            'selection':metadata,'policies':{}}
    synthetic_rollouts={k:rollout_metrics(pi,test,seed+3) for k,pi in policies.items()}
    for k,v in vals.items():
        w=v['weights']; final=w[:,-1]
        _, V=bellman(policies[k], P, R)
        q=np.mean([integrity(policies[k],pt) for pt in pts],axis=0)
        result['policies'][k]={'DR':float(v['dr'].mean()),'FQE':float(v['fqe'].mean()),
                              'WIS':float(np.average(v['g'],weights=final)),
                              'oracle_learning':float(V[0,test.s[:,0]].mean()),
                              'target_mass_retained_by_fold':v['coverage'],
                              'ESS_by_step':(w.sum(0)**2/np.maximum((w*w).sum(0),1e-15)).tolist(),
                              'terminal_ESS_below_illustrative_10pct':bool(final.sum()**2/max((final**2).sum(),1e-15)<.10*len(final)),
                              'terminal_weight_quantiles':np.quantile(final,[0,.5,.95,.99,1]).tolist(),
                              'simulated_on_policy_AUBTC':float(synthetic_rollouts[k][0].mean()),
                              'simulated_integrity_valid_loops_per_attention_unit':float(synthetic_rollouts[k][1].mean()),
                              'integrity':dict(zip(METRICS,q.tolist())),'preserved':preserved(q)}
    result['learning_full_minus_unconstrained']=paired_ci(vals['full']['dr']-vals['unconstrained']['dr'],test.groups,draws,seed+2)
    result['simulated_AUBTC_full_minus_unconstrained']=paired_ci(
        synthetic_rollouts['full'][0]-synthetic_rollouts['unconstrained'][0],
        test.groups,draws,seed+2)
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=2681)
    parser.add_argument('--draws',type=int,default=399)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    if args.draws<2:
        parser.error('--draws must be >=2')
    report=json.dumps(run(args.seed,args.draws),ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True)
        args.out.write_text(report,encoding='utf-8')
    else:
        print(report,end='')
