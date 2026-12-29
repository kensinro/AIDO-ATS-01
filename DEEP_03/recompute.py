import pandas as pd, numpy as np
from pathlib import Path
KEY=['task','seed','model','visibility']
D=pd.read_csv('trials.csv')
DEC=pd.read_csv('decisions.csv')
assert len(D)==11520 and D.groupby(KEY+['phase','quota']).size().eq(24).all()
assert not D.duplicated(KEY+['phase','quota','fault','severity','rate','rep']).any()
def metrics(g):
    a=g.groupby(['quota','fault','severity']).agg(h=('hits','sum'),k=('k','sum')).reset_index(); a['cov']=a.h/a.k.replace(0,np.nan)
    c=a[a.fault=='prediction'].pivot(index='quota',columns='severity',values='cov')
    u=g.groupby('quota').agg(utility=('utility','mean'),other=('other','mean'))
    z=g[g.fault=='prediction'].pivot(index=['quota','rate','rep'],columns='severity',values='hits'); rev=(z[.999]<z[.9]).groupby('quota').sum()
    u['moderate']=c[.9];u['severe']=c[.999];u['reversals']=rev
    return u
M=D.groupby(KEY+['phase']).apply(metrics,include_groups=False).reset_index()
B=M[M.quota==20].drop(columns='quota').rename(columns={x:x+'_base' for x in ['utility','other','moderate','severe','reversals']})
M=M.merge(B,on=KEY+['phase'],validate='many_to_one')
def feasible(m,mod=.02,sev=.05,rev=.25,other=.1):
    return (m.moderate>=m.moderate_base-mod)&(m.severe>=m.severe_base+sev)&(m.reversals<=(1-rev)*m.reversals_base)&(m.other<=m.other_base+other)&(m.quota!=20)
BASE=dict(mod=.02,sev=.05,rev=.25,other=.1)
M['original_pass']=feasible(M)
# one-factor grids fixed here before reading comparative outputs; positive severe gains ensure baseline not an alternative
grids={'other':[0,.05,.1,.2,.4,.8],'mod':[0,.01,.02,.04,.08],'sev':[.025,.05,.1],'rev':[0,.125,.25,.5]}
rows=[]; contexts=[]; quota_rows=[]
for axis,levels in grids.items():
 for level in levels:
    p=BASE|{axis:level}
    m=M.assign(feasible=feasible(M,**p))
    cal=m[m.phase=='selection']; test=m[m.phase=='test']
    # consistent with original idxmax on ascending quota
    picks=cal[cal.feasible].sort_values(['utility','quota'],ascending=[False,True]).drop_duplicates(KEY)[KEY+['quota']].rename(columns={'quota':'chosen'})
    test_exist=test.groupby(KEY).feasible.any().rename('test_exist').reset_index()
    cal_exist=cal.groupby(KEY).feasible.any().rename('cal_exist').reset_index()
    s=test_exist.merge(cal_exist,on=KEY).merge(picks,on=KEY,how='left').fillna({'chosen':20}).merge(test,left_on=KEY+['chosen'],right_on=KEY+['quota'],validate='one_to_one')
    assert len(s)==48
    if p==BASE:
        replay=s.merge(DEC,on=KEY);assert (replay.chosen_x==replay.chosen_y).all() and (replay.feasible==replay.chosen_test_pass).all()
    non=s.chosen!=20
    tp=(s.cal_exist&s.test_exist).sum(); fp=(s.cal_exist&~s.test_exist).sum();fn=(~s.cal_exist&s.test_exist).sum();tn=(~s.cal_exist&~s.test_exist).sum()
    fixed=test.groupby('quota').agg(feasible=('feasible','sum'),utility=('utility','mean'),other=('other','mean'),moderate=('moderate','mean'),severe=('severe','mean')).reset_index()
    fixed['axis']=axis;fixed['level']=level;quota_rows.append(fixed)
    # Original policy locked: retrospective endpoint reclassification only, to separate threshold relabeling from new selection
    lock=DEC[KEY+['chosen']].merge(test,left_on=KEY+['chosen'],right_on=KEY+['quota'])
    rows.append(dict(axis=axis,level=level,**p,outer_feasible_contexts=int(s.test_exist.sum()),selected=int(non.sum()),passes=int(s.feasible.sum()),fails=int((non&~s.feasible).sum()),fallback=int((~non).sum()),TP=int(tp),FP=int(fp),FN=int(fn),TN=int(tn),original_passes=int(s.original_pass.sum()),locked_original_policy_passes=int(lock.feasible.sum()),gain_pct=100*(s.utility.mean()/s.utility_base.mean()-1),other_delta=(s.other-s.other_base).mean(),moderate_pp=100*(s.moderate-s.moderate_base).mean(),severe_pp=100*(s.severe-s.severe_base).mean(),reversal_delta=(s.reversals-s.reversals_base).mean()))
    contexts.append(s.assign(axis=axis,level=level))
r=pd.DataFrame(rows)
print(r.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
print('Original failed contexts: minimum other increment needed, other criteria')
test=M[M.phase=='test'].merge(DEC,on=KEY);cases=test[(test.quota==test.chosen)&(test.quota!=20)&~test.original_pass].copy()
cases['other_delta']=cases.other-cases.other_base;cases['moderate_pp']=100*(cases.moderate-cases.moderate_base);cases['severe_pp']=100*(cases.severe-cases.severe_base)
print(cases[KEY+['quota','other_delta','moderate_pp','severe_pp','reversals','reversals_base']].to_string(index=False))
out=Path(__file__).resolve().parent
r.to_csv(out/'threshold_sensitivity.csv',index=False)
pd.concat(contexts,ignore_index=True).to_csv(out/'context_selections.csv',index=False)
pd.concat(quota_rows,ignore_index=True).to_csv(out/'fixed_quota_feasibility.csv',index=False)
cases.to_csv(out/'baseline_failure_margins.csv',index=False)
