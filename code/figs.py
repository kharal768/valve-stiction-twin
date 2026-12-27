"""Draws the figures of the paper from the result files.

Inputs: results/stiction_params.json, results/stiction_validation.csv, results/stiction_tracking.csv,
    results/three_loop_fidelity_stats.csv, results/pub_test_runs.csv, results/step_test_runs.csv,
    results/simc_test_runs.csv, results/rootcause_crossmodel.csv, results/physvalve_rootcause.csv,
    results/tuning_map.csv, results/describing_function.csv, results/release_factorial6.csv,
    results/predictive_interval.csv, results/factorial_windows.csv, results/opv_inference_*.csv
Outputs: figures/fig2_stiction.pdf, figures/fig2_stiction.png, figures/figS1_closedloop.pdf,
    figures/figS1_closedloop.png, figures/fig3_rootcause_compensation.pdf,
    figures/fig3_rootcause_compensation.png, figures/fig4_tuning_identifiability.pdf,
    figures/fig4_tuning_identifiability.png, figures/figS2_identifiability.pdf,
    figures/figS2_identifiability.png, figures/fig5_releases.pdf, figures/fig5_releases.png
Paper: fig2_stiction = Fig. 2, fig3_rootcause_compensation = Fig. 3, fig4_tuning_identifiability = Fig. 4, fig5_releases = Fig. 5,
    figS1_closedloop = Supplementary Fig. S1, figS2_identifiability = Supplementary Fig. S2.
"""
import numpy as np, pandas as pd, json, ast, matplotlib, matplotlib.patches
from paths import FIGURES
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common import load, he_stiction
R='../results'; F=FIGURES
BLUE,ORANGE,AQUA,YELLOW,MAG,GREEN='#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17'
INK='#191919'; INK2='#666666'; GRID='#e6e6e6'
TW=6.45   # manuscript text width (in); figures are drawn at this width and included at 100 %, so the smallest printed type is 7 pt
plt.rcParams.update({'font.size':8,'axes.labelsize':8,'axes.titlesize':8,'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,
    'axes.edgecolor':INK2,'axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK2,'axes.grid':True,'grid.color':GRID,'grid.linewidth':0.5,
    'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.0,'font.family':'DejaVu Sans','savefig.bbox':'tight','pdf.fonttype':42})
def title(ax,s): ax.set_title(s,loc='left',color=INK)
# ---------- Fig. 2: position-referenced stick-slip ----------
S=json.load(open(f'{R}/stiction_params.json')); df=load(3)
sl=slice(3000,3900); t=np.arange(900)
fig=plt.figure(figsize=(TW,4.2)); gs=fig.add_gridspec(2,3,height_ratios=[1,1],hspace=0.9,wspace=0.5)
a0=fig.add_subplot(gs[0,:2]); a1=fig.add_subplot(gs[0,2]); a2=fig.add_subplot(gs[1,0]); a3=fig.add_subplot(gs[1,1]); a4=fig.add_subplot(gs[1,2])
d=df['P1_LCV01D'].values; z=df['P1_LCV01Z'].values; s=S['LCV01']
zs=he_stiction(d.astype(float),s['fs'],s['fd'],0,0.0,z[0]-s['offset'])+s['offset']
a0.plot(t,d[sl],color=INK2,lw=0.8,label='demand $u$ (LCV01D)'); a0.plot(t,z[sl],color=BLUE,lw=1.4,label='measured position $x$ (LCV01Z)')
a0.plot(t,zs[sl],color=ORANGE,lw=1.0,ls='--',label='He model (identified on file 1)')
a0.set_xlabel('time (s)'); a0.set_ylabel('demand / position (% of span)'); a0.legend(frameon=False,loc='upper center',ncol=3,bbox_to_anchor=(0.5,-0.25),handlelength=1.8,columnspacing=1.0); title(a0,'(a) LCV01 stick–slip, test file 3')
a1.plot(d[:3600],z[:3600],color=BLUE,lw=0.4); a1.set_xlabel('demand $u$ (%)'); a1.set_ylabel('position $x$ (%)'); title(a1,'(b) $u$–$x$ phase plot')
V=pd.read_csv(f'{R}/stiction_validation.csv'); V=V[V.split=='test'].groupby('valve').mean(numeric_only=True)
idx=np.arange(3); w=0.26
for i,(col,c,lab) in enumerate([('real_move',INK2,'plant'),('sim_move',ORANGE,'He model'),('lin_move',BLUE,'linear valve')]):
    a2.bar(idx+(i-1)*w,V.loc[['LCV01','FCV03','PCV01'],col],w*0.92,color=c,label=lab)
a2.set_xticks(idx,['LCV01','FCV03','PCV01']); a2.set_ylabel('median slip size (%)'); a2.set_ylim(0,1.2); a2.grid(axis='x',visible=False)
a2.legend(frameon=False,loc='upper center',ncol=1,fontsize=7,bbox_to_anchor=(0.5,-0.16)); title(a2,'(c) slip size, files 2–4')
from common import load_all
dd=np.concatenate([x['P1_LCV01D'].values for x in load_all()]).astype(float); zz=np.concatenate([x['P1_LCV01Z'].values for x in load_all()]).astype(float)
from common import gap_and_size; gap,size,_,_,_=gap_and_size(dd,zz,0.15)   # whole movements, offset removed
a3.hexbin(gap,size,gridsize=35,extent=(0,2.0,0,1.6),cmap='Blues',mincnt=1,bins='log',linewidths=0)
a3.plot([0,2],[0,2],color=INK2,lw=0.6,ls=':'); a3.set_xlim(0,2); a3.set_ylim(0,1.6)
a3.set_xlabel('gap before movement (%)'); a3.set_ylabel('movement size (%)'); title(a3,'(d) LCV01 slips, all files'); a3.grid(False)
Tk=pd.read_csv(f'{R}/stiction_tracking.csv')
for v,c,mk in [('LCV01',BLUE,'o'),('PCV01',ORANGE,'s'),('FCV03',AQUA,'^')]:
    q=Tk[Tk.valve==v].reset_index(drop=True); a4.plot(np.arange(len(q))*6,q.fs,color=c,marker=mk,ms=2.8,lw=0.8,label=v)
a4.set_ylim(0.3,1.15); a4.set_xlabel('recorded time, concatenated (h)'); a4.set_ylabel('static band $f_s$ (%)'); title(a4,'(e) rolling 6-h re-identification')
a4.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(0.5,-0.25),fontsize=7,columnspacing=0.8)
fig.savefig(f'{F}/fig2_stiction.pdf'); fig.savefig(f'{F}/fig2_stiction.png',dpi=150)
# ---------- Supplementary Fig. S1: closed-loop twin vs plant ----------
from twin_three_loop import inputs3
I=inputs3(3); pl=slice(1800,7200); tt=np.arange(5400)/60+30
cb=np.load(f'{R}/three_loop_trace_all_sticky_f3.npz'); cn=np.load(f'{R}/three_loop_trace_all_repaired_f3.npz')
fig,ax=plt.subplots(4,1,figsize=(TW,5.4),sharex=True)
ax[0].plot(tt,I['SPL'][pl],color=INK,lw=0.9,label='set-point'); ax[0].plot(tt,I['L'][pl],color=INK2,lw=0.8,label='plant')
ax[0].plot(tt,cb['L'][pl],color=ORANGE,lw=0.9,label='twin, sticky valves'); ax[0].plot(tt,cn['L'][pl],color=BLUE,lw=0.9,label='twin, ideal valves')
ax[0].set_ylabel('level (mm)'); ax[0].legend(frameon=False,ncol=4,loc='lower left',bbox_to_anchor=(0,1.02),borderaxespad=0)
ax[1].plot(tt,I['ZL'][pl],color=INK2,lw=0.8); ax[1].plot(tt,cb['ZL'][pl],color=ORANGE,lw=0.9); ax[1].plot(tt,cn['ZL'][pl],color=BLUE,lw=0.9); ax[1].set_ylabel('LCV01 pos. (%)')
ax[2].plot(tt,I['P'][pl],color=INK2,lw=0.8); ax[2].plot(tt,cb['P'][pl],color=ORANGE,lw=0.9); ax[2].plot(tt,cn['P'][pl],color=BLUE,lw=0.9); ax[2].set_ylabel('pressure (bar)')
ax[3].plot(tt,I['SP3'][pl],color=INK,lw=0.9); ax[3].plot(tt,I['F3Z'][pl],color=INK2,lw=0.8); ax[3].plot(tt,cb['G'][pl],color=ORANGE,lw=0.9); ax[3].plot(tt,cn['G'][pl],color=BLUE,lw=0.9); ax[3].set_ylabel('outflow FT03Z\n(l/h)')
ax[3].set_xlabel('time (min), test file 3, after 30-min warm-up — twin driven only by the three set-points')
fig.tight_layout(); fig.savefig(f'{F}/figS1_closedloop.pdf'); fig.savefig(f'{F}/figS1_closedloop.png',dpi=150)
# ---------- Fig. 3: root causes and compensator trade-off ----------
Cc=pd.read_csv(f'{R}/three_loop_fidelity_stats.csv'); Cc=Cc.groupby('source').mean(numeric_only=True)
Tr=pd.concat([pd.read_csv(f'{R}/pub_test_runs.csv'),pd.read_csv(f'{R}/step_test_runs.csv'),pd.read_csv(f'{R}/simc_test_runs.csv')],ignore_index=True)
fig,ax=plt.subplots(1,2,figsize=(TW,3.3))
RC=pd.read_csv(f'{R}/rootcause_crossmodel.csv'); RC=RC[~RC.variant.str.startswith('frozen')]
rc=RC.groupby(['twin','variant']).iaeL.mean()
cal=Cc.iaeL
tw=[('3-loop, calibrated',{v:cal.loc[v] for v in ['all sticky','LCV01 repaired','PCV01 repaired','FCV03 repaired','all repaired']},ORANGE),
    ('3-loop, $\\kappa$=1',{v:rc.loc[('3-loop kappa=1',v)] for v in ['all sticky','LCV01 repaired','PCV01 repaired','FCV03 repaired','all repaired']},GREEN),
    ('2-loop, calibrated',{v:rc.loc[('2-loop calibrated',v)] for v in ['all sticky','LCV01 repaired','PCV01 repaired','all repaired']},BLUE)]
_pv=pd.read_csv(f'{R}/physvalve_rootcause.csv').groupby('case').iae.mean()
tw.append(('3-loop, physics valve',{'all sticky':_pv['installed'],'LCV01 repaired':_pv['LCV01 repaired'],'all repaired':_pv['all repaired']},'#8a5cc2'))
vars_=['LCV01 repaired','PCV01 repaired','FCV03 repaired','all repaired']; x=np.arange(len(vars_)); w=0.2
for i,(lab,d,c) in enumerate(tw):
    vals=[100*(d[v]/d['all sticky']-1) if v in d else np.nan for v in vars_]
    ax[0].bar(x+(i-1.5)*w,vals,w*0.92,color=c,label=lab)
    for j,vv in enumerate(vals):
        if np.isfinite(vv) and i==0: ax[0].text(x[j]+(i-1.5)*w,vv+(2 if vv>=0 else -7),f'{vv:+.0f}',ha='center',fontsize=7,color=INK)
ax[0].axhline(0,color=INK,lw=0.7); ax[0].set_xticks(x,['LCV01\nrepaired','PCV01\nrepaired','FCV03\nrepaired','all\nrepaired'],fontsize=7)
ax[0].set_ylabel('change in level IAE vs all sticky (%)'); ax[0].set_ylim(-80,45); ax[0].grid(axis='x',visible=False)
ax[0].legend(frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.2),columnspacing=0.6,labelspacing=0.3); title(ax[0],'(a) root-cause counterfactuals')
names={'none':('PI (as installed)',INK2,'o'),'deadband':('error deadband',YELLOW,'s'),'knocker':('knocker',MAG,'D'),'twomove':('two-move',GREEN,'^'),'retune':('robust retune',BLUE,'o'),'twomove_retune':('two-move + retune',ORANGE,'v'),'retune_ki':('$K_i$-only (unrestricted)',AQUA,'s'),'retune_ki57':('$K_i$-only, $K_i\\geq0.57$','#8c564b','P'),'df_retune':('DF retune (twin-free)','#8a5cc2','X'),'step_response':('step-response retune','#17becf','D'),'simc_tuned':('SIMC, $\\tau_c$ tuned','#bcbd22','^'),'bdcs':('published two-move','#d62728','*')}
for st,(lab,c,mk) in names.items():
    q=Tr[Tr.strategy==st]; ax[1].scatter(q.revL,q.iae,s=7,color=c,marker=mk,alpha=0.3,edgecolor='none')
    ax[1].scatter(q.revL.mean(),q.iae.mean(),s=70 if mk=='*' else 44,color=c,marker=mk,edgecolor=INK,linewidth=0.6,label=lab,zorder=3)
ax[1].set_xlabel('LCV01 reversals per hour (valve wear)'); ax[1].set_ylabel('mean |level error| (mm)')
ax[1].legend(frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.2),columnspacing=0.6,handletextpad=0.1,labelspacing=0.3); title(ax[1],'(b) compensators, 125 test runs of the twin')
fig.tight_layout(); fig.subplots_adjust(bottom=0.46,wspace=0.32); fig.savefig(f'{F}/fig3_rootcause_compensation.pdf'); fig.savefig(f'{F}/fig3_rootcause_compensation.png',dpi=150)
# ---------- Fig. 4: tuning map and harmonic balance; Supplementary Fig. S2: identifiability ----------
Tm=pd.read_csv(f'{R}/tuning_map.csv'); DF=pd.read_csv(f'{R}/describing_function.csv')
fig,axs=plt.subplots(1,3,figsize=(TW-0.2,2.45)); ax=list(axs)
for a,(col,ttl,cmap) in zip(ax[:2],[('iae','(a) median level IAE (mm)','Blues'),('revL','(b) LCV01 reversals per hour','Oranges')]):
    M_=Tm.pivot(index='ki_scale',columns='kp_scale',values=col); v=np.log10(M_.values) if col=='iae' else M_.values
    a.imshow(v,origin='lower',cmap=cmap,aspect='auto')
    for i in range(M_.shape[0]):
        for j in range(M_.shape[1]):
            val=M_.values[i,j]; a.text(j,i,f'{val:.1f}' if val<10 else f'{val:.0f}',ha='center',va='center',fontsize=7,color='white' if (v[i,j]-v.min())/(v.max()-v.min())>0.6 else INK)
    a.set_xticks(range(M_.shape[1]),M_.columns); a.set_yticks(range(M_.shape[0]),M_.index); a.grid(False)
    a.set_xlabel('$K_p$ scale'); a.set_ylabel('$K_i$ scale'); a.add_patch(matplotlib.patches.Rectangle((1.5,4.5),1,1,fill=False,edgecolor=INK,lw=1.4)); a.set_title(ttl,loc='left')
fam=[('installed',(DF.kp_scale==1)&(DF.ki_scale==1),'s',INK2),('$K_i$ reduced',(DF.kp_scale==1)&(DF.ki_scale<1),'o',BLUE),
     ('$K_p$ raised',(DF.kp_scale>1)&(DF.ki_scale==1),'^',GREEN),('robust retune',(DF.kp_scale>1)&(DF.ki_scale<1),'*',ORANGE)]
for lb,m,mk,c in fam: ax[2].plot(DF.twin_level_amp_mm[m],DF.hb_level_amp_mm[m],mk,color=c,ms=6 if mk=='*' else 4.5,label=lb,ls='none')
lim=max(DF.hb_level_amp_mm.max(),DF.twin_level_amp_mm.max())*1.1; ax[2].plot([0,lim],[0,lim],color=INK2,lw=0.7,ls=':'); ax[2].set_xlim(0,lim); ax[2].set_ylim(0,lim)
ax[2].legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(-0.04,1.04),handletextpad=0.1,handlelength=1.2,borderaxespad=0,labelspacing=0.25)
ax2b=ax[2].inset_axes([0.62,0.14,0.36,0.34]); ax2b.plot(DF.twin_period_s,DF.hb_period_s,'o',color=INK2,ms=2.5); pl_=[180,450]; ax2b.plot(pl_,pl_,color=INK2,lw=0.6,ls=':')
ax2b.set_xlim(*pl_); ax2b.set_ylim(*pl_); ax2b.set_xticks([200,400]); ax2b.set_yticks([200,400]); ax2b.tick_params(labelsize=7,length=2,pad=1); ax2b.set_title('period (s)',fontsize=7,pad=2); ax2b.grid(False)
ax[2].set_xlabel('amplitude, twin (mm)'); ax[2].set_ylabel('amplitude, harm. balance (mm)'); ax[2].set_title('(c) limit cycle: prediction vs twin',loc='left')
fig.tight_layout(); fig.savefig(f'{F}/fig4_tuning_identifiability.pdf'); fig.savefig(f'{F}/fig4_tuning_identifiability.png',dpi=150)
fig,ax3=plt.subplots(1,1,figsize=(4.6,3.2)); ax=[None,None,None,ax3]
FS_POS=json.load(open(f'{R}/stiction_params.json'))['LCV01']['fs']
for f_,c,lb in [('opv_inference_synth_11',ORANGE,'synthetic, seed 11 (true $f_s$=%.2f)'%FS_POS),('opv_inference_synth_12','#b5560f','synthetic, seed 12'),('opv_inference_1',BLUE,'plant file 1'),('opv_inference_2',AQUA,'plant file 2'),('opv_inference_3',MAG,'plant file 3'),('opv_inference_4',YELLOW,'plant file 4')]:
    g=pd.read_csv(f'{R}/{f_}.csv').groupby('fs').J.min(); ax[3].plot(g.index,g.values/g.values.min(),marker='o',ms=3,color=c,label=lb)
ax[3].axvline(FS_POS,color=INK,lw=0.9,ls='--'); ax[3].set_xlabel('candidate static band $f_s$ (%)'); ax[3].set_ylabel('mismatch $J$ / min $J$')
ax[3].legend(frameon=False,fontsize=7,ncol=2,loc='upper center',bbox_to_anchor=(0.5,-0.2),columnspacing=0.8); ax[3].set_title('OP/PV-only identifiability (dashed: position-referenced)',loc='left')
fig.tight_layout(); fig.savefig(f'{F}/figS2_identifiability.pdf'); fig.savefig(f'{F}/figS2_identifiability.png',dpi=150)
print('figs ok')
# ---------- Fig. 5: release factorial ----------
FA=pd.read_csv(f'{R}/release_factorial6.csv',dtype={'release':str}); PI=pd.read_csv(f'{R}/predictive_interval.csv',dtype={'release':str}).set_index('release')
WD=pd.read_csv(f'{R}/factorial_windows.csv',dtype={'release':str})
fig,ax=plt.subplots(1,2,figsize=(TW,2.2)); FAC6=['Kp','Ki','Kf','LCV01','PCV01','FCV03']
labs=[('none','none',BLUE),('Kp','$K_p$',GREEN),('Ki','$K_i$',ORANGE),('Kf','$K_f$',MAG),('LCV01','LCV01',AQUA),('FCV03','FCV03','#8a5cc2'),('all','all',INK)]
for a_,tag in zip(ax,['21.03','22.04']):
    f=FA[FA.release==tag]; vals=[]
    for k,_,_ in labs:
        q={kk:0 for kk in FAC6}
        if k=='all': q={kk:1 for kk in q}
        elif k!='none': q[k]=1
        m=np.ones(len(f),bool)
        for kk in FAC6: m&=(f[kk]==q[kk]).values
        vals.append(f[m].iae.item())
    xx=np.arange(len(labs)); a_.bar(xx,vals,0.68,color=[c for _,_,c in labs])
    pr=PI.loc[tag]; a_.errorbar(xx[-1],vals[-1],yerr=[[vals[-1]-pr.pi90_lo],[pr.pi90_hi-vals[-1]]],color=INK2,capsize=3,lw=1)
    w=WD[(WD.release==tag)&(WD.Kp==1)&(WD.Ki==1)&(WD.Kf==1)&(WD.valves==1)]; pl=w.plant.values
    rng=np.random.default_rng(0); bs=[pl[rng.integers(0,len(pl),len(pl))].mean() for _ in range(4000)]; lo,hi=np.percentile(bs,[2.5,97.5])
    a_.axhspan(lo,hi,color=INK2,alpha=0.18,lw=0); a_.axhline(pl.mean(),color=INK2,lw=1.2,ls='--')
    for i,v in enumerate(vals): a_.text(i-(0.22 if i==len(vals)-1 else 0),v+0.12,f'{v:.1f}',ha='right' if i==len(vals)-1 else 'center',fontsize=7,color=INK)
    a_.set_xticks(xx,[l for _,l,_ in labs],fontsize=7); a_.set_xlabel('settings switched to release values'); a_.set_ylabel(f'level IAE, {tag} (mm)'); a_.grid(axis='x',visible=False)
    a_.set_ylim(0,max(vals+[pr.pi90_hi])*1.15)
title(ax[0],'(a) release 21.03 (lower $K_i$, healthier valves)'); title(ax[1],'(b) release 22.04 (near-replicate of 23.05)')
from matplotlib.lines import Line2D; from matplotlib.patches import Patch
hd=[Line2D([0],[0],color=INK2,ls='--',lw=1.2),Patch(color=INK2,alpha=0.18),Line2D([0],[0],color=INK2,marker='_',ms=8,lw=1)]
fig.legend(hd,['plant, measured','plant 95% CI over 6-h windows','twin 90% predictive interval'],frameon=False,ncol=3,fontsize=7,loc='lower center',bbox_to_anchor=(0.5,0.0))
fig.tight_layout(); fig.subplots_adjust(bottom=0.34,wspace=0.3); fig.savefig(f'{F}/fig5_releases.pdf'); fig.savefig(f'{F}/fig5_releases.png',dpi=150)
print('fig7 ok')
