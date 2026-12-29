import pandas as pd, numpy as np
d=pd.read_csv('trials.csv'); dec=pd.read_csv('decisions.csv')
keys=['task','seed','model','visibility']
assert not d.duplicated(keys+['phase','quota','fault','severity','rate','rep']).any()
assert d.groupby(keys+['phase','quota']).size().eq(24).all()
def metrics(g):
    a=g.groupby(['quota','fault','severity']).agg(h=('hits','sum'),k=('k','sum')).reset_index(); a['cov']=a.h/a.k.replace(0,np.nan)
    c=a[a.fault=='prediction'].pivot(index='quota',columns='severity',values='cov')
    u=g.groupby('quota').agg(utility=('utility','mean'),other=('other','mean'))
    z=g[g.fault=='prediction'].pivot(index=['quota','rate','rep'],columns='severity',values='hits'); rev=(z[.999]<z[.9]).groupby('quota').sum()
    u['moderate']=c[.9];u['severe']=c[.999];u['reversals']=rev
    b=u.loc[20];u['feasible']=(u.moderate>=b.moderate-.02)&(u.severe>=b.severe+.05)&(u.other<=b.other+.1)&(u.reversals<=.75*b.reversals)
    return u
m=d.groupby(keys+['phase']).apply(metrics,include_groups=False).reset_index()
test=m[m.phase=='test'].merge(dec,on=keys)
assert len(test)==240
check=test[test.quota==test.chosen]; assert (check.feasible==check.chosen_test_pass).all()
cal=m[m.phase=='selection']; correct=cal.groupby(keys).apply(lambda g: int(g[g.feasible].sort_values(['utility','quota'],ascending=[False,True]).iloc[0].quota) if g.feasible.any() else 20,include_groups=False).rename('replay').reset_index().merge(dec,on=keys);assert (correct.replay==correct.chosen).all()
b=test[test.quota==20].utility.mean()
def row(name,t,weight=1):
    return dict(policy=name,utility=t.utility.mean(),gain_pct=100*(t.utility.mean()/b-1),moderate=t.moderate.mean(),severe=t.severe.mean(),other=t.other.mean(),rev=t.reversals.mean(),feasible=t.feasible.mean()*48,nonbaseline=(t.quota!=20).mean()*48)
rows=[row('q'+str(q),test[test.quota==q]) for q in [0,5,10,15,20]]+[row('uniform random quota',test),row('adaptive',check),row('feasible oracle+fallback',test[test.quota==test.test_oracle])]
print(pd.DataFrame(rows).to_string(index=False));print('dec groups')
check=check.copy();check['group']=np.select([check.quota==20,check.feasible,check.test_feasible==0],['fallback','success','false positive'],default='wrong choice')
agg=check.groupby('group').utility_delta.agg(['count','mean','sum']);agg['gain_pct_contribution']=100*agg['sum']/48/b;print(agg)
print('relative gain shares',agg['sum']/agg['sum'].sum())
print('oracle / adapted utility',rows[-1]['utility'],rows[-2]['utility'])
print('selected contexts candidates',check.loc[check.quota!=20,keys+['quota','test_oracle','feasible','test_feasible','utility_delta']].to_string(index=False))
print('partition feasibility failures within selections')
non=check[check.quota!=20].merge(test[test.quota==20][keys+['moderate','severe','other','reversals']],on=keys,suffixes=('','_base'))
for col,mask in {'mod': non.moderate<non.moderate_base-.02,'sev':non.severe<non.severe_base+.05,'other':non.other>non.other_base+.1,'rev':non.reversals>.75*non.reversals_base}.items():print(col,int(mask.sum()))
from pathlib import Path
out=Path(__file__).resolve().parent
pd.DataFrame(rows).to_csv(out/'policy_comparison.csv',index=False)
agg.to_csv(out/'utility_decomposition.csv')
check.to_csv(out/'selected_contexts.csv',index=False)
test.to_csv(out/'outer_context_quota_metrics.csv',index=False)
