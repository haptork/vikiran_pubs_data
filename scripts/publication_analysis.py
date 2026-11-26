#!/usr/bin/env python3
"""Loop-barrier figure from the stored circular-equivalent loop diameter (circular_diameter)."""
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/wmddpa-matplotlib')
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze import CASES, STYLE, MU, B_MOBILE, M, ALPHA

HERE=Path(__file__).resolve().parent
KEY=['case','trial','cascade_id']
LOOPKEY=KEY+['cluster_id','loop_index']


def main():
    loops=pd.read_csv(HERE/'data/loops.csv',dtype={'cluster_id':str,'bv_type':str})
    assert len(loops)==16392
    joined=loops
    selected=joined[(joined.loop_type=='interstitial')&joined.bv_type.isin(['111','100'])].copy()
    moments=selected.groupby(KEY).agg(sum_d_nm=('diameter_nm','sum'),
        sum_length_nm=('length_nm','sum'),sum_span_nm=('max_diameter_nm','sum'),
        n_components=('loop_index','size')).reset_index()
    snapshots=pd.read_csv(HERE/'data/snapshots.csv')
    frames=snapshots.merge(moments,on=KEY,how='left',validate='one_to_one')
    for col in ['sum_d_nm','sum_length_nm','sum_span_nm','n_components']:
        frames[col]=frames[col].fillna(0)
    frames['B_m2']=frames.sum_d_nm*1e-9/frames.volume_m3
    frames['B_perimeter_m2']=frames.sum_length_nm*1e-9/(np.pi*frames.volume_m3)
    frames['B_span_m2']=frames.sum_span_nm*1e-9/frames.volume_m3
    frames['root_B_m1']=np.sqrt(frames.B_m2)
    frames['conditional_sigma_GPa']=M*MU*B_MOBILE*ALPHA*frames.root_B_m1/1e9
    matching=pd.read_csv(HERE/'results/dose_matching.csv')
    accepted=matching[matching.accepted].rename(columns={'nearest_dpa':'matched_dpa'})
    milestones=accepted.merge(frames,on=KEY,validate='many_to_one')
    quantities=['dpa','B_m2','B_perimeter_m2','B_span_m2','root_B_m1','conditional_sigma_GPa']
    summary=milestones.groupby(['case','dpa_target'])[quantities].agg(['mean','std']).reset_index()
    summary.columns=['_'.join(filter(None,c)) for c in summary.columns]
    counts=milestones.groupby(['case','dpa_target']).size().rename('n_trials').reset_index()
    summary=summary.merge(counts,on=['case','dpa_target'],validate='one_to_one')
    groups={'all_four':CASES,'three_loop_forming':['DND-20keV','DND-50keV','SNAP-50keV']}
    spreads=[]
    for dose,q in summary.groupby('dpa_target'):
        for name,cases in groups.items():
            s=q[q.case.isin(cases)]
            if len(s)!=len(cases):continue
            row=dict(group=name,dpa=dose)
            for col in ['B_m2','B_perimeter_m2','B_span_m2','root_B_m1','conditional_sigma_GPa']:
                values=s[col+'_mean'];row[col+'_spread']=float(values.max()/values.min()) if values.min()>0 else np.nan
            spreads.append(row)
    spreads=pd.DataFrame(spreads)
    output=HERE/'publication';output.mkdir(exist_ok=True)
    frames.to_csv(output/'per_frame.csv',index=False)
    milestones.to_csv(output/'per_trial_milestones.csv',index=False)
    summary.to_csv(output/'case_summary.csv',index=False)
    spreads.to_csv(output/'case_group_spreads.csv',index=False)
    # Paired-trajectory bootstrap, preserving within-trajectory dose correlation.
    rng=np.random.default_rng(2083);n_bootstrap=10000;means_low=[];means_high=[];coverage={}
    for case in groups['three_loop_forming']:
        low=milestones[(milestones.case==case)&(milestones.dpa_target==.01)].set_index('trial')
        high=milestones[(milestones.case==case)&(milestones.dpa_target==.2)].set_index('trial')
        common=low.index.intersection(high.index);assert len(common)>=3
        a=low.loc[common,'B_m2'].to_numpy();b=high.loc[common,'B_m2'].to_numpy()
        indices=rng.integers(0,len(common),size=(n_bootstrap,len(common)))
        means_low.append(a[indices].mean(axis=1));means_high.append(b[indices].mean(axis=1))
        coverage[case]=[int(t) for t in common]
    early=np.stack(means_low);late=np.stack(means_high)
    ratio_early=early.max(axis=0)/early.min(axis=0)
    ratio_late=late.max(axis=0)/late.min(axis=0)
    bootstrap=dict(n_resamples=n_bootstrap,seed=2083,paired_trials=coverage,
        early_spread_percentile_95=np.quantile(ratio_early,[.025,.975]).tolist(),
        late_spread_percentile_95=np.quantile(ratio_late,[.025,.975]).tolist(),
        reduction_factor_percentile_95=np.quantile(ratio_early/ratio_late,[.025,.975]).tolist(),
        note='Exploratory descriptive resampling, not a pre-specified significance test or asymptote estimate.')
    (output/'paired_bootstrap.json').write_text(json.dumps(bootstrap,indent=2)+'\n')
    plt.rcParams.update({'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42})
    fig,axs=plt.subplots(1,2,figsize=(7.2,2.85),layout='constrained')
    for case in CASES:
        color,marker,ls=STYLE[case];q=summary[summary.case==case].sort_values('dpa_target')
        axs[0].errorbar(q.dpa_mean,q.B_m2_mean/1e15,yerr=q.B_m2_std/1e15,color=color,
            marker=marker,ls=ls,capsize=2,ms=3,lw=1,label=case.replace('DND-','DND-BN ').replace('SNAP-','SNAP ').replace('keV',' keV'))
        axs[1].errorbar(q.dpa_mean,q.conditional_sigma_GPa_mean,
            yerr=q.conditional_sigma_GPa_std,color=color,marker=marker,ls=ls,capsize=2,ms=3,lw=1)
    axs[0].set_ylabel(r'$B_{\rm loop}=V^{-1}\sum_j d_j$ ($10^{15}$ m$^{-2}$)')
    axs[0].set_title('(a) Loop barrier measure')
    axs[1].set_title('(b) Conditional loop-only strengthening')
    axs[1].set_ylabel(r'$\Delta\sigma_{\rm loop}$ (GPa)')
    axs[1].set_ylim(bottom=0)
    axs[1].text(.03,.96,r'$\alpha=0.15;\ \mu=161$ GPa'+'\n'+r'$M=3.06;\ b=0.2741$ nm',
                transform=axs[1].transAxes,va='top',fontsize=7)
    for ax in axs:
        ax.set_xscale('log');ax.set_xlim(.009,.22);ax.set_xlabel('Dose (dpa)');ax.grid(True,alpha=.2)
    handles,labels=axs[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=4,fontsize=7,frameon=False)
    fig.savefig(output/'fig_loop_barrier.pdf');fig.savefig(output/'fig_loop_barrier.png',dpi=240)
    metrics=dict(diameter_definition='stored circular_diameter = 2 sqrt(hull_area / pi), hull_area = alpha-shape area of the loop projected onto its habit plane',
        n_components=len(loops),
        dose_relative_tolerance=.05,obstacle_population='Recognized significant interstitial 111/100 loop components; no TEM filter',
        all_four_included_in_figure=True,
        strengthening_parameters=dict(alpha_loop=ALPHA,mu_GPa=MU/1e9,
                                      taylor_factor=M,b_mobile_nm=B_MOBILE*1e9),
        strengthening_interpretation='Conditional loop-only increment, evaluated per trajectory before averaging')
    (output/'methods.json').write_text(json.dumps(metrics,indent=2)+'\n')
    print(summary[summary.dpa_target.isin([.01,.1,.2])].to_string(index=False))
    print(spreads[spreads.dpa.isin([.01,.1,.2])].to_string(index=False))
    print(json.dumps(bootstrap,indent=2))


if __name__=='__main__':main()
