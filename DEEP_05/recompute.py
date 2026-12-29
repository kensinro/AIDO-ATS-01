import pandas as pd, numpy as np, sys
from pathlib import Path
R6=Path(sys.argv[1]);R5=Path(sys.argv[2]);out=Path(__file__).resolve().parent
KEY=['task','seed','model','visibility']; SC=['fault','severity','rate','rep']
D=pd.read_csv(R6/'trials.csv');DEC=pd.read_csv(R6/'decisions.csv')
assert len(D)==11520 and D.groupby(KEY+['phase','quota']).size().eq(24).all()
assert not D.duplicated(KEY+['phase','quota']+SC).any()
def metrics(g):
 a=g.groupby(['quota','fault','severity']).agg(h=('hits','sum'),k=('k','sum')).reset_index();a['cov']=a.h/a.k.replace(0,np.nan)
 c=a[a.fault=='prediction'].pivot(index='quota',columns='severity',values='cov')
 u=g.groupby('quota').agg(utility=('utility','mean'),other=('other','mean'))
 z=g[g.fault=='prediction'].pivot(index=['quota','rate','rep'],columns='severity',values='hits')
 u['moderate']=c[.9];u['severe']=c[.999];u['reversals']=(z[.999]<z[.9]).groupby('quota').sum()
 return u
M=D.groupby(KEY+['phase']).apply(metrics,include_groups=False).reset_index()
B=M[M.quota==20].drop(columns='quota').rename(columns={x:x+'_base' for x in ['utility','other','moderate','severe','reversals']})
M=M.merge(B,on=KEY+['phase'],validate='many_to_one')
M['d_util']=M.utility-M.utility_base;M['d_mod']=M.moderate-M.moderate_base;M['d_sev']=M.severe-M.severe_base;M['d_other']=M.other-M.other_base;M['d_rev']=M.reversals-M.reversals_base
# positive margin = meets criterion; preserve exact original predicate for feasibility
M['margin_mod']=M.moderate-(M.moderate_base-.02);M['margin_sev']=M.severe-(M.severe_base+.05);M['margin_other']=M.other_base+.1-M.other;M['margin_rev']=.75*M.reversals_base-M.reversals
M['feasible']=(M.margin_mod>=0)&(M.margin_sev>=0)&(M.margin_other>=0)&(M.margin_rev>=0)
T=M[M.phase=='test'];C=M[M.phase=='selection'];S=DEC.merge(T,left_on=KEY+['chosen'],right_on=KEY+['quota'],validate='one_to_one')
assert (S.feasible==S.chosen_test_pass).all() and np.allclose(S.d_util,S.utility_delta)
S['group']=np.select([(S.chosen==20)&(S.test_feasible>0),S.chosen==20,S.feasible,S.test_feasible==0],['FN fallback','TN fallback','TP success','FP selection'],default='TP wrong quota')
cols=['d_util','d_mod','d_sev','d_other','d_rev','margin_mod','margin_sev','margin_other','margin_rev']
S=S.merge(C[KEY+['quota']+cols],left_on=KEY+['chosen'],right_on=KEY+['quota'],suffixes=('','_cal'),validate='one_to_one')
assert len(S)==48
P=D[D.phase=='test'].drop(columns='chosen').merge(DEC[KEY+['chosen']],on=KEY)
p=P[P.quota==P.chosen].merge(P[P.quota==20],on=KEY+SC,suffixes=('','_base'),validate='one_to_one')
p['du']=p.utility-p.utility_base;p['dh']=p.hits-p.hits_base;p['do']=p.other-p.other_base
for x in ['du','dh','do']:
 a=p.groupby(KEY)[x].agg(['mean','min','max','std',lambda z:(z>0).sum(),lambda z:(z<0).sum(),lambda z:(z==0).sum()]);a.columns=[x+'_'+n for n in ['mean','min','max','sd','positive','negative','ties']];S=S.merge(a.reset_index(),on=KEY)
assert np.allclose(S.du_mean,S.d_util)
classes=p.groupby(KEY+['fault','severity']).agg(k=('k','sum'),hits=('hits','sum'),static_hits=('hits_base','sum'),n=('du','size')).reset_index()
classes['cov']=classes.hits/classes.k.replace(0,np.nan);classes['static_cov']=classes.static_hits/classes.k.replace(0,np.nan)
def group(g):
 selected=g.chosen.ne(20);return pd.Series(dict(n=len(g),selected=selected.sum(),outer_exists=(g.test_feasible>0).sum(),success=g.feasible.sum(),wrong=(selected&~g.feasible).sum(),accuracy=((g.cal_feasible>0)==(g.test_feasible>0)).mean(),negative_utility=(g.d_util<0).sum(),mean_gain_pct=100*g.d_util.mean()/g.utility_base.mean(),gain_abs=g.d_util.mean(),moderate_pp=100*g.d_mod.mean(),severe_pp=100*g.d_sev.mean(),other_delta=g.d_other.mean()))
groups=pd.concat([S.groupby(axis).apply(group,include_groups=False).reset_index().rename(columns={axis:'level'}).assign(axis=axis) for axis in ['visibility','task','model','seed','group']],ignore_index=True)
print('GROUPS');print(groups.to_string(index=False))
print('RANGE');print(S[cols].describe().to_string())
print('SELECTED RANGE');print(S.loc[S.chosen!=20,cols].describe().to_string())
print('PAIRED SCENARIO WITHIN SELECTED');print(p[p.chosen!=20][['du','dh','do']].agg(['min','max','mean','std']).to_string());print(p[p.chosen!=20][['du','dh','do']].apply(lambda c:pd.Series({'positive':(c>0).sum(),'tie':(c==0).sum(),'negative':(c<0).sum()})))
print('FN & wrong details');print(S[S.group.isin(['FN fallback','TP wrong quota','FP selection'])][KEY+['group','chosen','test_oracle','d_util','margin_mod','margin_sev','margin_other','margin_rev','margin_other_cal']].to_string(index=False))
# sensitivity to removing one of four task families, not a confidence interval
loo=[]
for t in S.task.unique():
 r=group(S[S.task!=t]);loo.append({'excluded_task':t,**r.to_dict()})
loo=pd.DataFrame(loo);print('LOO');print(loo.to_string(index=False))
spl=pd.read_csv(R6/'splits.csv'); overlaps=[]
for t,g in spl.groupby('task'):
 a,b=sorted(g.seed.unique());i=set(g[(g.seed==a)&(g.role=='test')].row);j=set(g[(g.seed==b)&(g.role=='test')].row)
 overlaps.append(dict(task=t,test_rows_a=len(i),test_rows_b=len(j),intersection=len(i&j),jaccard=len(i&j)/len(i|j)))
print('OVERLAP',overlaps)
# R5 omitted strategies and component metrics, pooled class denominators across contexts; not independent inference
r=pd.read_csv(R5/'trials.csv');assert len(r)==9216 and r.groupby(['method']).size().eq(1152).all()
rc=r.groupby(['method','fault','severity','visibility']).agg(hits=('hits','sum'),denominator=('k','sum'),utility=('utility','mean'),other=('other_alerts','mean')).reset_index();rc['coverage']=rc.hits/rc.denominator.replace(0,np.nan)
rs=r.groupby('method').agg(utility=('utility','mean'),other=('other_alerts','mean')).reset_index()
rv=r[r.fault=='prediction'].pivot(index=KEY+['rate','rep','method'],columns='severity',values='hits');rev=(rv[.999]<rv[.9]).groupby('method').sum().rename('reversals').reset_index();rs=rs.merge(rev,on='method')
rp=rc[rc.fault=='prediction'].pivot(index='method',columns=['severity','visibility'],values='coverage');rp.columns=['coverage_'+str(a)+'_vis_'+str(b) for a,b in rp.columns];rs=rs.merge(rp.reset_index(),on='method');rl=rc[rc.fault=='label'].pivot(index='method',columns='visibility',values='coverage');rl.columns=['label_cov_vis_'+str(a) for a in rl.columns];rs=rs.merge(rl.reset_index(),on='method')
print('R5 ALL STRATEGIES');print(rs.to_string(index=False))
S.to_csv(out/'r6_context_diagnostics.csv',index=False);groups.to_csv(out/'r6_group_summary.csv',index=False);classes.to_csv(out/'r6_class_denominators.csv',index=False);p[KEY+SC+['chosen','utility','utility_base','hits','hits_base','other','other_base','du','dh','do']].to_csv(out/'r6_paired_scenarios.csv',index=False);M.to_csv(out/'r6_all_quota_phase_margins.csv',index=False);loo.to_csv(out/'r6_leave_one_task_out.csv',index=False);pd.DataFrame(overlaps).to_csv(out/'r6_test_overlap.csv',index=False);rc.to_csv(out/'r5_class_components.csv',index=False);rs.to_csv(out/'r5_all_strategies.csv',index=False)
oracle=S[S.group.isin(['FN fallback','TP wrong quota'])].merge(C,left_on=KEY+['test_oracle'],right_on=KEY+['quota'],suffixes=('','_oracle_cal'))
oracle.to_csv(out/'r6_missed_oracle_calibration_margins.csv',index=False)
print('MISSED OUTER ORACLE CALIBRATION MARGINS')
print(oracle[KEY+['group','test_oracle','margin_mod_oracle_cal','margin_sev_oracle_cal','margin_other_oracle_cal','margin_rev_oracle_cal','feasible_oracle_cal']].to_string(index=False))
print('Visibility gain share',S.groupby('visibility').d_util.sum()/S.d_util.sum())
