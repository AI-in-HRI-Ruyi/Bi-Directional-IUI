"""Synthetic sensitivity: fixed instructional time, independent teacher attention."""
import argparse
import json
from pathlib import Path
import numpy as np
from experiments import trajectory_ablation as t
import replicate as base

SETTINGS={'Helpful action':.20,'No learning effect':0.,'Misguided action':-.20}
POLICIES={'Full constraints':[.95,.95,.95,.95],'Unconstrained joint':[.35,.35,.35,.35]}
METRICS=('delayed_gain_pp','attention_minutes','valid_loops_per_10_minutes',
         'discounted_learning','AUBTC','decision_correct_percent')

def roll(bank, external, policy, effect, attention_scale=1.):
    flags=t.rollouts(policy,bank,'resource_tradeoff',keep=True)
    flags_arr=np.asarray(t.PROFILES)[flags['profile']]
    responsive,verified,fresh,uptake,complete=np.moveaxis(flags_arr,-1,0)
    # Decision is judged against the generated learner need; a changed decision
    # can be correct or incorrect. No teacher-attention term enters mastery.
    correct=external['decision']<.60+effect*uptake
    task_gain=.024+.018*correct+.006*(external['gain']-.5)
    p0=bank['mastery_start'];p=np.column_stack((p0,p0[:,None]+np.cumsum(task_gain,axis=1)))
    assert np.max(p)<=1.0
    pre=(external['test']<p0[None,:]).mean(0)
    post=(external['test']<p[:,-1][None,:]).mean(0)
    accept=(flags['scores'][...,:4]>=.90).all(-1)
    # Realised presentation/response timing and teacher time are independently recorded.
    latency=.45+.38*external['latency']+.14*complete-.16*uptake
    count=(accept&(latency<=.88)).sum(1)
    spent=attention_scale*(.24+.06*external['attention']+.08*fresh+.06*complete+.12*uptake).sum(1)
    return {'metrics':np.stack([(post-pre)*100,spent,count,np.sum(task_gain*base.GAMMA**np.arange(base.H),1),
                                base.aubtc(np.broadcast_to(5*np.arange(base.H+1),p.shape),p),
                                correct.mean(1)*100],axis=-1),
            'integrity':flags['scores'][...,:4].mean((0,1))}

def aggregate(metrics,idx):
    x=metrics[idx]
    m=x.mean(axis=1 if idx.ndim==2 else 0)
    m[...,2]=10*m[...,2]/m[...,1]
    return m

def run(teachers=48,draws=599,seed=2604):
    bank=t.draws(seed,teachers);n=len(bank['groups'])
    rng=np.random.default_rng(seed+1)
    external={k:rng.random((n,base.H)) for k in ('decision','gain','latency','attention')}
    external['test']=rng.random((32,n))
    pair=np.stack([base.hier_draw(bank['groups'],rng) for _ in range(draws)])
    ids=np.arange(n);out={}
    for label,effect in SETTINGS.items():
        data={k:roll(bank,external,p,effect) for k,p in POLICIES.items()}
        means=[aggregate(x['metrics'],ids) for x in data.values()]
        boots=[aggregate(x['metrics'],pair) for x in data.values()]
        out[label]={'decision_probability_shift_with_uptake':effect,
                    'means_by_arm':dict(zip(POLICIES,[dict(zip(METRICS,m.tolist())) for m in means])),
                    'integrity_by_arm':{k:dict(zip(t.NAMES,x['integrity'].tolist())) for k,x in data.items()},
                    'difference_full_minus_unconstrained':dict(zip(METRICS,(means[0]-means[1]).tolist())),
                    'paired_CI95':dict(zip(METRICS,np.quantile(boots[0]-boots[1],[.025,.975],axis=0).T.tolist()))}
    return {'scope':'synthetic sensitivity only','flows':n,'rounds':base.H,
            'instructional_minutes_both_arms':20,'seed':seed,'resamples':draws,
            'policy_settings_held_from_prior_preview':POLICIES,'scenarios':out}

def figure(result,out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(12,7))
    fig.set_facecolor('white')
    fig.subplots_adjust(left=.22,right=.96,top=.79,bottom=.18,wspace=.32,hspace=.64)
    ink='#183349'; dim='#516b81'; cs=['#057c74','#577488','#ab5233']
    labels=list(SETTINGS); y=range(2,-1,-1); cases=result['scenarios']
    panels=[('A  Delayed learning gain','delayed_gain_pp','Percentage points'),
            ('B  Discounted learning value','discounted_learning','Discounted mastery change'),
            ('C  Teacher attention','attention_minutes','Minutes per 20-minute flow'),
            ('D  Effective interaction capacity','valid_loops_per_10_minutes','Valid loops per 10 teacher-attention minutes')]
    for i,(ax,(title,k,unit)) in enumerate(zip(axes.flat,panels)):
        ax.axvline(0,color='#82929d',lw=1,ls='--')
        for j,lab in enumerate(labels):
            v=cases[lab]['difference_full_minus_unconstrained'][k];lo,hi=cases[lab]['paired_CI95'][k]
            ax.errorbar(v,2-j,xerr=[[max(0,v-lo)],[max(0,hi-v)]],color=cs[j],fmt=['o','D','s'][j],capsize=4,lw=2,ms=7)
        ax.set(yticks=list(y),yticklabels=labels if i%2==0 else ['', '', ''],ylim=(-.5,2.5),xlabel=unit)
        ends=[0.,*(v for s in cases.values() for v in s['paired_CI95'][k])];d=max(ends)-min(ends)
        ax.set_xlim(min(ends)-.12*d,max(ends)+.12*d)
        ax.xaxis.set_major_locator(MaxNLocator(5));ax.tick_params(axis='y',length=0)
        ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.22)
        ax.set_title(title,loc='left',weight='bold',color=ink,pad=10)
    fig.text(.12,.927,'Learning and teacher time are separate outcomes',fontsize=21,color=ink,weight='bold')
    fig.text(.12,.876,'SYNTHETIC SENSITIVITY  /  Full constraints minus unconstrained, same 20 minutes for students',fontsize=10.4,color=dim)
    fig.text(.12,.082,'Points and paired 95% intervals use the same 1,152 simulated flows. Teacher attention is measured separately.',fontsize=9.6,color=dim)
    fig.text(.12,.047,'Scenario differences are stipulated, not classroom evidence. No empirical result is replaced.',fontsize=9.6,color=dim)
    for ext in ('png','pdf'):fig.savefig(out/f'IUI_Fixed_Time_Learning_and_Attention_Synthetic.{ext}',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,default=Path('experiments'));a=p.parse_args()
    a.out_dir.mkdir(exist_ok=True,parents=True)
    r=run();(a.out_dir/'fixed_time_learning_results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    figure(r,a.out_dir)
