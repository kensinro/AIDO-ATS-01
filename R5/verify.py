from pathlib import Path
import pandas as pd,numpy as np
P=Path(__file__).parent
D=pd.read_csv(P/'trials.csv');Q=pd.read_csv(P/'query_trace.csv');S=pd.read_csv(P/'splits.csv');A=pd.read_csv(P/'displacement.csv'); K='task seed model visibility fault severity rate rep'.split(); T=K+['method']; checks={}
def test(name,condition):
 checks[name]=bool(condition);assert condition,name
# independent record-level recomputation, not full deployed core replay
test('eight methods per matched scenario',D.groupby(K).method.nunique().eq(8).all())
test('matched injected fault denominators',D.groupby(K).k.nunique().eq(1).all())
test('query uniqueness and budget',Q.groupby(T).row.nunique().eq(20).all() and Q.groupby(T).size().eq(20).all())
test('query order contiguous',Q.groupby(T).step.agg(['min','max','nunique']).eq([1,20,20]).all().all())
test('disjoint train calibration test roles',S.groupby(['task','seed','row']).role.nunique().eq(1).all())
merged=Q.merge(S,on=['task','seed','row'],how='left',validate='many_to_one');test('queries restricted to test',merged.role.eq('test').all())
R=Q.groupby(T).utility.sum().rename('replayed').reset_index().merge(D,on=T,validate='one_to_one');test('exact utility replay',np.allclose(R.replayed,R.utility))
base=D[D.method=='static'][K+['utility','hits']].rename(columns={'utility':'base_u','hits':'base_h'});other=D[D.method.isin(['recoverable','conditional_conflict','protected10','protected15'])][T+['utility','hits']];B=A.merge(base,on=K,validate='many_to_one').merge(other,on=T,validate='one_to_one');test('displacement utility accounting',np.allclose(B.added_utility-B.dropped_utility,B.utility-B.base_u));test('displacement fault hit accounting',((B.gained_hits-B.lost_hits)==(B.hits-B.base_h)).all())
test('all new task identities',set(D.task).isdisjoint({'wine_unseen','synthetic_unseen_0','synthetic_unseen_1','iris','digits','breast_cancer'}))
test('utility nonnegative and bounded by available',((D.utility>=0)&(D.utility<=D.available_utility)).all());test('coverage domain',((D.hits>=0)&(D.hits<=D.k)).all())
pd.DataFrame(checks.items(),columns=['check','pass']).to_csv(P/'regression_results.csv',index=False);print(checks)
