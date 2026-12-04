"""Synthetic preview of the comparison aligned with bidirectional augmentation."""
from pathlib import Path
import argparse
import json
import numpy as np

from experiments import trajectory_ablation as t
import replicate as base

KEYS=('loops_per_10_attention_minutes','discounted_learning','AUBTC')
ARMS=('full','unconstrained')

def simulate(p,bank):
    r=t.rollouts(p,bank,'resource_tradeoff',keep=True)
    states=np.asarray(t.PROFILES)[r['profile']]
    _,_,fresh,uptake,complete=np.moveaxis(states,-1,0)
    # Same generated timing/attention equation and exogenous ranks in both arms.
    attention=.24+.06*bank['u'][0]+.08*fresh+.06*complete+.12*uptake
    within=(.45+.38*bank['u'][4]+.14*complete-.16*uptake)<=.88
    valid=(r['scores'][...,:4]>=.90).all(-1)&within
    return {'q':r['scores'][...,:4].mean(axis=1),
            'count':valid.sum(1),'attention':attention.sum(1),
            'discounted_learning':r['discounted_learning'],'AUBTC':r['AUBTC']}

def totals(r,i):
    return np.array([10*r['count'][i].sum()/r['attention'][i].sum(),
                     r['discounted_learning'][i].mean(),r['AUBTC'][i].mean()])

def run(draws=599):
    train=t.draws(22214,24);test=t.draws(22314,48)
    fitted=t.fit(train,'resource_tradeoff',.03)
    data={k:simulate(fitted[k][1],test) for k in ARMS}
    allids=np.arange(len(test['groups']))
    point=np.stack([totals(data[k],allids) for k in ARMS])
    qmean=np.stack([data[k]['q'].mean(0) for k in ARMS])
    b=[];bq=[]
    rng=np.random.default_rng(2681)
    for _ in range(draws):
        i=base.hier_draw(test['groups'],rng)
        v=np.stack([totals(data[k],i) for k in ARMS]);b.append(v[0]-v[1])
        bq.append(np.stack([data[k]['q'][i].mean(0) for k in ARMS]))
    return {'scope':'Synthetic only: no original classroom data or estimates.',
            'flows':len(allids),'draws':draws,'arms':list(ARMS),
            'controls':{k:fitted[k][1].tolist() for k in ARMS},
            'gates':t.NAMES,'thresholds':t.TAU.tolist(),
            'gate_means':qmean.tolist(),'gate_marginal_CI95':np.quantile(bq,[.025,.975],axis=0).tolist(),
            'all_gates_pass':{k:bool(np.all(qmean[j]>=t.TAU)) for j,k in enumerate(ARMS)},
            'metrics':list(KEYS),'levels':point.tolist(),'paired_deltas':(point[0]-point[1]).tolist(),
            'paired_CI95':np.quantile(b,[.025,.975],axis=0).tolist(),
            'attention_is_simulated':True,'teacher_decision_comes_from_simulated_response':True}

def draw(r,out):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11})
    ink='#142e43'; blue='#146d97'; ochre='#ac4d27'; gray='#627585'
    fig=plt.figure(figsize=(12,7.2),facecolor='white')
    outer=fig.add_gridspec(1,2,left=.17,right=.95,bottom=.20,top=.72,wspace=.47,width_ratios=[1.08,1])
    ax=fig.add_subplot(outer[0,0])
    names=['TC  Intent response','TF  Intent fidelity','SC  Teacher response','SF  Evidence fidelity']
    vals=np.array(r['gate_means']);ci=np.array(r['gate_marginal_CI95'])
    y=np.arange(3,-1,-1)
    for j, (label,co,marker) in enumerate([('Full bidirectional constraints',blue,'o'),('Unconstrained joint policy',ochre,'s')]):
        ax.errorbar(vals[j],y+(.075 if j==0 else -.075),xerr=[vals[j]-ci[0,j],ci[1,j]-vals[j]],fmt=marker,
                    color=co,lw=2,capsize=3,ms=7)
    ax.plot(r['thresholds'],y,'|',color=ink,ms=17,mew=1.7)
    ax.set(yticks=y,yticklabels=names,ylim=(-.55,3.55),xlim=(.25,1.04),xlabel='Integrity score (0–1)')
    ax.grid(axis='x',color='#dbe3e8')
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.set_title('A  Does each integrity gate pass?',loc='left',fontweight='bold',color=ink,pad=12)
    inner=outer[0,1].subgridspec(3,1,hspace=.83)
    labels=['Valid loops per 10 teacher-attention minutes','Discounted learning value','AUBTC (goal-aligned mastery area)']
    lo,hi=np.array(r['paired_CI95']); ds=r['paired_deltas']
    for i,label in enumerate(labels):
        a=fig.add_subplot(inner[i,0])
        left,right=min(0,lo[i]),max(0,hi[i]);gap=max(.012,(right-left)*.17)
        a.axvline(0,ymax=.42,color=gray,lw=1,ls='--')
        a.errorbar(ds[i],.34,xerr=[[ds[i]-lo[i]],[hi[i]-ds[i]]],fmt='D',color=blue,lw=2,capsize=5,ms=7)
        a.set(xlim=(left-gap,right+gap),ylim=(0,1.05),yticks=[])
        a.spines[['top','right','left']].set_visible(False)
        a.xaxis.set_major_locator(MaxNLocator(5))
        a.text(.01,.81,label,color=ink,weight='bold',fontsize=9.5,transform=a.transAxes)
        fmt='{:+.1f}' if i==0 else '{:+.3f}'
        desc=f"{fmt.format(ds[i])}  [{fmt.format(lo[i])}, {fmt.format(hi[i])}]"
        a.text(.99,.49,desc,color=gray,ha='right',va='bottom',fontsize=8.3,transform=a.transAxes)
    fig.text(.601,.745,'B  What changes in scale and learning?',color=ink,weight='bold',fontsize=11)
    fig.text(.603,.139,'Full minus unconstrained; each row has its own units.',color=gray,fontsize=9)
    fig.text(.14,.925,'Do dual constraints preserve and scale interaction?',fontsize=21,weight='bold',color=ink)
    fig.text(.14,.875,'SYNTHETIC PREVIEW ONLY  /  Same simulated evaluation flows in both arms',fontsize=11,color=gray)
    leg=[Line2D([0],[0],marker=m,color=c,ls='none',label=l,ms=8) for l,c,m in
         [('Full constraints',blue,'o'),('Unconstrained joint',ochre,'s'),('Prespecified gate threshold',ink,'|')]]
    fig.legend(handles=leg,loc='upper left',bbox_to_anchor=(.13,.842),ncol=3,frameon=False,fontsize=10)
    fig.text(.14,.105,'A: Marginal intervals by policy.  B: Paired 95% intervals, resampling teachers, classes and student participations.',color=gray,fontsize=9.2)
    fig.text(.14,.067,'Valid loops must pass all four gates and finish on time. Attention minutes are simulated. No classroom effect estimates.',color=gray,fontsize=9.2)
    for fmt in ('png','pdf'):fig.savefig(out/f'IUI_Bidirectional_Results_Synthetic_Preview.{fmt}',dpi=200)
    plt.close(fig)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out-dir',type=Path,default=Path('experiments'));a=p.parse_args()
    a.out_dir.mkdir(parents=True,exist_ok=True);r=run()
    (a.out_dir/'bidirectional_preview_results.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    draw(r,a.out_dir)
