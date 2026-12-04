"""Reproduce two synthetic method figures without classroom data."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np

from experiments import evidence_boundary as ev

CELLS=list(itertools.product((0,1),repeat=2))  # LC-LF, LC-HF, HC-LF, HC-HF
CONTRASTS=np.array([[-1,0,1,0],[0,-1,0,1],[1,-1,-1,1]])
CONTRAST_LABELS=('HC vs LC at LF','HC vs LC at HF','Interaction')
OUTCOMES=('Correct next teaching decision (%)','Delayed mastery gain (pp)')

def generate(seed, teachers, synergy):
    rng=np.random.default_rng(seed)
    shape=(teachers,2,4,3)
    u=rng.random((4,*shape))
    initial=rng.uniform(.2,.55,shape)
    need=u[0]<.5
    routing=u[1]<.84             # shared backwards across all arms
    attend=u[2]<.88
    fallback=np.zeros_like(need)                # same default: move on rather than remediate
    item_draw=rng.random((24,*shape))
    outcomes=[]; manip=[]
    for c,f in CELLS:
        fp,bp=ev.fixture(bool(c),bool(f),True,True,True)
        q=ev.score(fp,bp)
        manip.append({k:q[k] for k in ('TC','TF','SC','SF')})
        # The independent student-work signal has known accuracy under the toy DGP.
        # The interaction is planted on this link, not included in the score definition.
        cue_correct=u[3]<(.58+.06*c+.12*f+synergy*c*f)
        cue=np.where(cue_correct,need,~need)
        teacher_choice=np.where(routing&attend,cue,fallback)
        correct=(teacher_choice==need).astype(float)
        post_probability=initial+.03+.055*correct+.012*f-.006*c
        delayed=(item_draw<post_probability).mean(axis=0)
        outcomes.append(np.stack([correct*100,(delayed-initial)*100],axis=-1))
    return np.stack(outcomes,axis=-2),manip

def analyze(data, draws, seed):
    # Reuse the identical teacher, class and student draw for every cell/outcome.
    rng=np.random.default_rng(seed)
    teachers=data.shape[0]
    mean=data.mean(axis=(0,1,2,3))
    boot=[]
    for _ in range(draws):
        th=rng.integers(teachers,size=(teachers,1,1))
        cl=rng.integers(2,size=(teachers,2,1))
        st=rng.integers(4,size=(teachers,2,4))
        boot.append(data[th,cl,st].mean(axis=(0,1,2,3)))
    boot=np.asarray(boot)
    return {'cell_means':mean.tolist(),'cell_marginal_CI95':np.quantile(boot,[.025,.975],axis=0).tolist(),
            'paired_contrasts':(CONTRASTS@mean).tolist(),
            'paired_CI95':np.quantile(np.einsum('ki,bim->bkm',CONTRASTS,boot),[.025,.975],axis=0).tolist()}

def outcome_plot(res,out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig,axes=plt.subplots(2,2,figsize=(12,8.2),height_ratios=[1.25,1])
    fig.subplots_adjust(left=.14,right=.95,bottom=.13,top=.82,wspace=.32,hspace=.50)
    ink='#122940'; blue='#126a9b'; rust='#ad4a27'
    main=res['scenarios']['planted_interaction']
    mean=np.array(main['cell_means']);mci=np.array(main['cell_marginal_CI95'])
    ctr=np.array(main['paired_contrasts']);cci=np.array(main['paired_CI95'])
    names=('A  Next teaching decision','B  Delayed learning gain')
    for i in range(2):
        ax=axes[0,i];ax.set_title(names[i],loc='left',fontweight='bold',color=ink,pad=10)
        for j,(color,marker,line,label) in enumerate([(rust,'s','--','Low fidelity (LF)'),(blue,'o','-','High fidelity (HF)')]):
            ids=[j,j+2]; ys=mean[ids,i];lo,hi=mci[:,ids,i]
            ax.errorbar(np.array([0,1])+(.025 if j else -.025),ys,yerr=[ys-lo,hi-ys],
                        color=color,marker=marker,ls=line,lw=2.3,ms=6,capsize=4,label=label)
        ax.set(xlim=(-.20,1.20),xticks=[0,1],xticklabels=['Low (LC)','High (HC)'],
               xlabel='Forward contingency',ylabel=OUTCOMES[i])
        ax.yaxis.set_major_locator(MaxNLocator(5));ax.grid(axis='y',alpha=.22)
        ax.spines[['top','right']].set_visible(False)
        bot=axes[1,i];bot.set_title('Paired differences', loc='left',fontsize=11,fontweight='bold',color=ink)
        for j,color in enumerate([rust,blue,ink]):
            x=ctr[j,i];lo,hi=cci[:,j,i]
            bot.errorbar(x,2-j,xerr=[[x-lo],[hi-x]],fmt='D' if j==2 else 'o',color=color,lw=2,capsize=4)
        bot.axvline(0,c='#78838d',lw=1)
        bot.set(yticks=[2,1,0],yticklabels=CONTRAST_LABELS if i==0 else ['','',''],
                xlabel='Change (percentage points)',ylim=(-.5,2.5))
        bot.xaxis.set_major_locator(MaxNLocator(5));bot.grid(axis='x',alpha=.20)
        bot.spines[['top','right','left']].set_visible(False);bot.tick_params(axis='y',length=0)
    fig.text(.14,.949,'Forward contingency × fidelity',fontsize=24,weight='bold',color=ink)
    fig.text(.14,.902,'SYNTHETIC METHOD CHECK  /  Planted interaction; identical backward pathway',fontsize=11,color='#3d556b')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.965,.896),ncol=2,frameon=False)
    fig.text(.14,.055,'Top: cell means and marginal 95% intervals. Bottom: paired hierarchical 95% intervals on contrasts.',fontsize=9,color=ink)
    fig.text(.14,.030,'Interaction = (HC − LC at HF) − (HC − LC at LF). No classroom data or effect estimates.',fontsize=9,color=ink)
    for name in ('png','pdf'):fig.savefig(out/f'IUI_Forward_Factorial_Synthetic.{name}',dpi=200,facecolor='white')
    plt.close(fig)

def overview(out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(12,6.8));ax.set(xlim=(0,12),ylim=(0,6.8));ax.axis('off')
    fig.subplots_adjust(0,0,1,1)
    ink='#132b40'; sub='#36546e'
    def box(x,y,w,h,title,body,color='#ecf5fa', edge='#c6dbe9'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=.12',
                                   fc=color,ec=edge,lw=1.1))
        ax.text(x+.18,y+h-.23,title,va='top',color=ink,weight='bold',fontsize=11.5)
        ax.text(x+.18,y+h-.54,body,va='top',color=sub,fontsize=9.6,linespacing=1.35)
    ax.text(.46,6.22,'IUI experimental design at a glance',color=ink,fontsize=25,weight='bold')
    ax.text(.46,5.83,'METHOD OVERVIEW  /  Separate measurement, intervention and estimation',color=sub,fontsize=11)
    ax.text(.47,5.31,'01  Trace the evidence',color=ink,weight='bold',fontsize=13)
    for i,(t,b) in enumerate([('Teacher intent','Goal, method, help cap'),('AI action','Planned and delivered'),
                              ('Student evidence','Work + uncertain inference'),('Shown report','Exact version shown'),
                              ('Teacher decision','Observed next action')]):
        x=.48+i*2.25
        box(x,4.10,2.04,.91,t,b)
        if i<4:ax.annotate('',(x+2.24,4.55),(x+2.06,4.55),arrowprops={'arrowstyle':'->','color':'#5e788b','lw':1.2})
    ax.text(.47,3.61,'02  Three questions, three comparisons',color=ink,weight='bold',fontsize=13)
    conf=[('A  Forward 2×2','Does response to intent help more\nwhen delivery preserves intent?\nVary TC and TF; hold backward fixed.'),
          ('B  Four-gate ablation','Which constraint changes the policy?\nRemove TC, TF, SC or SF one at a time.\nKeep candidates and draws matched.'),
          ('C  Off-policy diagnostics','Are the logged policies comparable?\nCheck overlap, weight tails and ESS;\nreport if support changes the target.')]
    for i,(t,b) in enumerate(conf):box(.48+3.71*i,1.96,3.53,1.35,t,b,'#f3f6fb','#ccd7e3')
    ax.text(.47,1.47,'03  Report distinct outcomes',color=ink,weight='bold',fontsize=13)
    box(.48,.48,10.95,.74,'Decision quality   ·   Learning gain and cost   ·   Evidence integrity',
        'Synthetic diagnostics verify the method. Classroom effects require original or new empirical data.',
        '#edf4f0','#c5dbc8')
    for fmt in ('png','pdf'):fig.savefig(out/f'IUI_Experiment_Overview.{fmt}',dpi=200,facecolor='white')
    plt.close(fig)

def run(seed=2681,teachers=96,draws=999):
    res={'scope':'Synthetic method check; planted and additive-control generative models.',
         'seed':seed,'teachers':teachers,'flows_per_cell':teachers*24,'resamples':draws,
         'cells':['LC-LF','LC-HF','HC-LF','HC-HF'],'outcomes':list(OUTCOMES),
         'contrasts':list(CONTRAST_LABELS),'scenarios':{}}
    for name,synergy in [('planted_interaction',.18),('additive_null',0.)]:
        values,checks=generate(seed,teachers,synergy)
        res['scenarios'][name]=analyze(values,draws,seed+1)
    res['manipulation_checks']=checks
    return res

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out-dir',type=Path,default=Path('experiments'))
    a=p.parse_args();a.out_dir.mkdir(parents=True,exist_ok=True)
    report=run()
    (a.out_dir/'forward_factorial_results.json').write_text(json.dumps(report,indent=2)+'\n')
    outcome_plot(report,a.out_dir);overview(a.out_dir)
