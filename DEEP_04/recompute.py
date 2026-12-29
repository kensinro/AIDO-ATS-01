import pandas as pd, numpy as np
from pathlib import Path
KEY=['task','seed','model','visibility']
D=pd.read_csv('trials.csv');DEC=pd.read_csv('decisions.csv')
assert len(D)==11520 and D.groupby(KEY+['phase','quota']).size().eq(24).all()
assert not D.duplicated(KEY+['phase','quota','fault','severity','rate','rep']).any()
# From eval_pool: other = P+L-hit; original utility = P+S+L.
# inject never changes labels except f=label, and all visible mismatches are injected labels;
# therefore L=hits on label scenarios; L=0 otherwise. P counts cumulative >=.9.
D['L']=np.where(D.fault=='label',D.hits,0)
D['P']=D.hits+D.other-D.L
D['S']=D.utility-D.hits-D.other
D['M']=D.P-D.S
for c in ['L','P','S','M']:
 assert D[c].between(0,20).all() and (D[c]==D[c].astype(int)).all()
assert (D.S<=D.P).all() and (D.P+D.L==D.hits+D.other).all()
assert (D.M+2*D.S+D.L==D.utility).all()
assert (D.loc[(D.fault=='prediction')&(D.severity==.999),'S']>=D.loc[(D.fault=='prediction')&(D.severity==.999),'hits']).all()
assert (D.loc[(D.fault=='prediction')&(D.severity==.9),'M']>=D.loc[(D.fault=='prediction')&(D.severity==.9),'hits']).all()
# alternative weights (disjoint moderate-only, severe, label): diagnostic only, not downstream value
W={'original':(1,2,1),'nonnested_equal':(1,1,1),'severe_1.5':(1,1.5,1),'severe_3':(1,3,1),'moderate_2':(2,2,1),'label_2':(1,2,2),'injected_hits_only':None}
def metrics(g):
 a=g.groupby(['quota','fault','severity']).agg(h=('hits','sum'),k=('k','sum')).reset_index();a['cov']=a.h/a.k.replace(0,np.nan)
 c=a[a.fault=='prediction'].pivot(index='quota',columns='severity',values='cov')
 u=g.groupby('quota').agg(utility=('utility','mean'),other=('other','mean'),M=('M','mean'),S=('S','mean'),L=('L','mean'),hits=('hits','mean'))
 z=g[g.fault=='prediction'].pivot(index=['quota','rate','rep'],columns='severity',values='hits');rev=(z[.999]<z[.9]).groupby('quota').sum()
 u['moderate']=c[.9];u['severe']=c[.999];u['reversals']=rev
 b=u.loc[20];u['feasible']=(u.moderate>=b.moderate-.02)&(u.severe>=b.severe+.05)&(u.other<=b.other+.1)&(u.reversals<=.75*b.reversals)
 return u
M=D.groupby(KEY+['phase']).apply(metrics,include_groups=False).reset_index()
cal=M[M.phase=='selection'].copy();test=M[M.phase=='test'].copy()
b=test[test.quota==20].set_index(KEY); lock=DEC[KEY+['chosen']].merge(test,left_on=KEY+['chosen'],right_on=KEY+['quota'])
comp=[]
for q in range(0,21,5):
 s=test[test.quota==q];r=s[['M','S','L','utility','hits','moderate','severe','other']].mean()
 comp.append({'policy':f'q{q}',**r.to_dict()})
r=lock[['M','S','L','utility','hits','moderate','severe','other']].mean();comp.append({'policy':'adaptive_locked',**r.to_dict()})
comp=pd.DataFrame(comp)
print('COMPONENTS');print(comp.to_string(index=False))
rows=[];choices=[];decomp=[]
for name,w in W.items():
 for m in [cal,test]:
    m['score']=m.hits if w is None else w[0]*m.M+w[1]*m.S+w[2]*m.L
 baseline=test[test.quota==20].score.mean()
 # hits-only retrospective diagnostic: injection truth known to experiment evaluator but not operator, do not reselect or equate with deployable reward
 sel=cal[cal.feasible].sort_values(['score','quota'],ascending=[False,True]).drop_duplicates(KEY)[KEY+['quota']].rename(columns={'quota':'new_choice'})
 orig=DEC[KEY+['chosen']]
 pick=orig.merge(sel,on=KEY,how='left').fillna({'new_choice':20})
 if name=='original': assert (pick.chosen==pick.new_choice).all()
 locked=orig.merge(test,left_on=KEY+['chosen'],right_on=KEY+['quota'])
 candidates=[(f'q{q}',test[test.quota==q]) for q in range(0,21,5)]+[('random_uniform_quota',test),('locked_adaptive',locked)]
 if w is not None:
    revised=pick.merge(test,left_on=KEY+['new_choice'],right_on=KEY+['quota'])
    candidates += [('calibration_reselected_quota',revised)]
    choices.append(revised.assign(spec=name))
 for policy,s in candidates:
    rows.append(dict(spec=name,policy=policy,score=s.score.mean(),gain_pct=100*(s.score.mean()/baseline-1),moderate=s.moderate.mean(),severe=s.severe.mean(),other=s.other.mean(),outer_pass_expected_count=s.feasible.mean()*48,changed_vs_original=int((pick.chosen!=pick.new_choice).sum()) if policy=='calibration_reselected_quota' else None))
 if w is not None:
    p=locked.merge(b.reset_index()[KEY+['M','S','L','feasible']],on=KEY,suffixes=('','_base'))
    p['group']=np.where(p.chosen==20,'fallback',np.where(p.feasible,'success','failed'))
    for group,g in p.groupby('group'):
       diff=(g.M-g.M_base)*w[0]+(g.S-g.S_base)*w[1]+(g.L-g.L_base)*w[2]
       decomp.append(dict(spec=name,group=group,contexts=len(g),gain_pp=100*diff.sum()/48/baseline,delta_sum=diff.sum()))
R=pd.DataFrame(rows);A=pd.DataFrame(decomp)
print('GAIN PCT');print(R.pivot(index='spec',columns='policy',values='gain_pct').to_string())
print('RESELECT');print(R[R.policy=='calibration_reselected_quota'].to_string(index=False))
print('DECOMP');print(A.pivot(index='spec',columns='group',values='gain_pp').to_string())
print('paired locked delta in component means:',comp.loc[comp.policy=='adaptive_locked',['M','S','L']].iloc[0]-comp.loc[comp.policy=='q20',['M','S','L']].iloc[0])
out=Path(__file__).resolve().parent
D.to_csv(out/'trial_components.csv',index=False)
comp.to_csv(out/'component_summary.csv',index=False);R.to_csv(out/'spec_sensitivity.csv',index=False);A.to_csv(out/'gain_decomp.csv',index=False);pd.concat(choices).to_csv(out/'reselected_contexts.csv',index=False)
