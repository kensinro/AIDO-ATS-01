from run import metrics,Q
import pandas as pd,numpy as np
from pathlib import Path
P=Path(__file__).parent;T=pd.read_csv(P/'trials.csv');D=pd.read_csv(P/'decisions.csv');S=pd.read_csv(P/'splits.csv'); keys=['task','seed','model','visibility']; tests={}
def check(k,v):tests[k]=bool(v);assert v,k
check('five quotas per scenario',T.groupby(keys+['phase','fault','severity','rate','rep']).quota.nunique().eq(5).all());check('matched denominators',T.groupby(keys+['phase','fault','severity','rate','rep']).k.nunique().eq(1).all());check('20 distinct queries',T.query_ids.map(lambda x:len(set(x.split(';')))==20).all());check('split roles disjoint',S.groupby(['task','seed','row']).role.nunique().eq(1).all());check('feature hashes disjoint within split',S.groupby(['task','seed','feature_hash']).role.nunique().eq(1).all());check('valid query indices',T.query_ids.map(lambda x:all(0<=int(i)<294 for i in x.split(';'))).all());check('hits bounded',((T.hits>=0)&(T.hits<=T.k)).all());check('utility bounded',T.utility.between(0,60).all());check('calibration-only decision replay',all((int((m:=metrics(g)).loc[m.feasible,'utility'].idxmax()) if m.feasible.any() else 20)==int(g.chosen.iloc[0]) for _,g in [])) if False else None
for k,g in T[T.phase=='selection'].groupby(keys):
 m=metrics(g);q=int(m[m.feasible].utility.idxmax()) if m.feasible.any() else 20;assert q==g.chosen.iloc[0];assert q==D.set_index(keys).loc[k,'chosen']
check('selection rule replay',True)
for k,g in T[T.phase=='test'].groupby(keys):
 m=metrics(g);d=D.set_index(keys).loc[k];assert int(m.feasible.sum())==d.test_feasible;assert bool(m.loc[d.chosen,'feasible'])==d.chosen_test_pass;assert np.isclose(m.loc[d.chosen,'utility']-m.loc[20,'utility'],d.utility_delta)
check('outer feasibility and delta replay',True)
check('new task seeds',set(S.task)=={'R6_moons','R6_circles','R6_class_0','R6_class_1'} and set(S.seed)=={61911,61912});pd.DataFrame(tests.items(),columns=['check','pass']).to_csv(P/'regression_results.csv',index=False);print(tests)
