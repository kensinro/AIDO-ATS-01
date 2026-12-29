from previous import *
from itertools import product
Q=(0,5,10,15,20)
# selection criterion fixed before outer evaluation: per visibility, moderate coverage >= baseline-2pp,
# severe >= baseline+5pp, other alerts <= baseline+.1, reversal reduction >=25%; otherwise fallback static.
# Reversal calculated separately on matched scenario pairs.
def metrics(d):
 a=d.groupby(['quota','fault','severity']).agg(h=('hits','sum'),k=('k','sum')).reset_index(); a['cov']=a.h/a.k.replace(0,np.nan)
 c=a[a.fault=='prediction'].pivot(index='quota',columns='severity',values='cov')
 u=d.groupby('quota').agg(utility=('utility','mean'),other=('other','mean'))
 z=d[d.fault=='prediction'].pivot(index=['quota','rate','rep'],columns='severity',values='hits'); rev=(z[.999]<z[.9]).groupby('quota').sum()
 u['moderate']=c[.9];u['severe']=c[.999];u['reversals']=rev
 b=u.loc[20];u['feasible']=(u.moderate>=b.moderate-.02)&(u.severe>=b.severe+.05)&(u.other<=b.other+.1)&(u.reversals<=.75*b.reversals)
 return u

def eval_pool(p0,y,g,risk,reg,seed,phase,vis):
 rows=[]
 for f,s in [('clean',0),('prediction',.9),('prediction',.999),('label',1)]:
  for rate,rep in product((.02,.1),range(3)):
   rng=np.random.default_rng(np.random.SeedSequence([seed,phase,int(vis*10),int(rate*100),rep]));p,o,ix=inject(p0,y,vis,f,s,rate,rng);truth=set(ix);u=utility(p,o,y)
   rr=np.random.default_rng(seed+rep+900);order=rr.permutation(len(p));tie=np.empty(len(p));tie[order]=np.arange(len(p))*1e-10
   b=risk[bins(p)]+.12*np.isfinite(o)+.65*(np.isfinite(o)&(np.where(o==1,1-p,p)>=.9-1e-12)); base=np.argsort(-(b-tie))[:20].tolist();rank=np.argsort(-(np.maximum(0,reg.predict(features(p,o)))-tie)).tolist()
   flags,q=audit(p,o,g,risk,lambda i:int(y[i]),'dual0',np.random.default_rng(seed+rep+900),20);assert q==base
   for quota in Q:
    keep=base[:quota];q=keep+[i for i in rank if i not in keep][:20-quota];assert len(set(q))==20
    pred=np.where(y[q]==1,1-p[q],p[q])>=.9-1e-12;lab=np.isfinite(o[q])&(o[q]!=y[q]); hit=sum(i in truth and ((f=='prediction' and a) or (f=='label' and b)) for i,a,b in zip(q,pred,lab)); other=int(pred.sum()+lab.sum()-hit)
    rows.append(dict(fault=f,severity=s,rate=rate,rep=rep,quota=quota,k=len(ix),hits=hit,utility=u[q].sum(),other=other,queries=len(q),query_ids=';'.join(map(str,q))))
 return pd.DataFrame(rows)

def main():
 data=[('R6_moons',make_moons(n_samples=1600,noise=.34,random_state=61901)),('R6_circles',make_circles(n_samples=1600,noise=.24,factor=.55,random_state=61902))]+[(f'R6_class_{j}',make_classification(n_samples=1600,n_features=18,n_informative=5,n_redundant=4,weights=[.7,.3] if j==0 else [.92,.08],class_sep=[.9,.55][j],flip_y=[.03,.09][j],random_state=61903+j)) for j in range(2)]
 allrows=[]; decisions=[]; splits=[]
 for name,(X,y) in data:
  for seed in (61911,61912):
   tr,h=train_test_split(np.arange(len(y)),test_size=.55,stratify=y,random_state=seed);ca,h=train_test_split(h,train_size=1/3,stratify=y[h],random_state=seed+1);sel,te=train_test_split(h,test_size=.5,stratify=y[h],random_state=seed+2)
   assert len(set(np.concatenate([tr,ca,sel,te])))==len(y)
   splits.extend((name,seed,int(i),role,hashlib.sha256(np.asarray(X[i],dtype='<f8').tobytes()).hexdigest()) for role,ids in [('train',tr),('fit_cal',ca),('select_cal',sel),('test',te)] for i in ids)
   for model,est in [('tree',DecisionTreeClassifier(random_state=seed)),('knn',make_pipeline(StandardScaler(),KNeighborsClassifier(5))),('lr',make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)))]:
    est.fit(X[tr],y[tr]);pc=est.predict_proba(X[ca])[:,1];risk,_=fit_risk(pc,y[ca],(X[ca,0]>np.median(X[tr,0])).astype(int)); xx=[];zz=[];rng=np.random.default_rng(seed+550)
    for v,f,s,rep in [(v,f,s,r) for v in (.2,1.) for f,s in [('clean',0),('prediction',.9),('prediction',.999),('label',1)] for r in range(8)]:
     p,o,_=inject(pc,y[ca],v,f,s,.05,rng);xx.append(features(p,o));zz.append(utility(p,o,y[ca]))
    reg=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=5,random_state=seed).fit(np.vstack(xx),np.concatenate(zz))
    for v in (.2,1.):
     a=eval_pool(est.predict_proba(X[sel])[:,1],y[sel],(X[sel,0]>np.median(X[tr,0])).astype(int),risk,reg,seed,1,v);m=metrics(a); feasible=m[m.feasible];chosen=int(feasible.utility.idxmax()) if len(feasible) else 20
     # Outer evaluated only after locked selection. Oracle quota retrospective diagnostic, not deployed.
     b=eval_pool(est.predict_proba(X[te])[:,1],y[te],(X[te,0]>np.median(X[tr,0])).astype(int),risk,reg,seed,2,v);n=metrics(b);nf=n[n.feasible];oracle=int(nf.utility.idxmax()) if len(nf) else 20
     decisions.append(dict(task=name,seed=seed,model=model,visibility=v,chosen=chosen,cal_feasible=len(feasible),test_feasible=len(nf),test_oracle=oracle,chosen_test_pass=bool(n.loc[chosen,'feasible']),utility_delta=n.loc[chosen,'utility']-n.loc[20,'utility']))
     for phase,d in [('selection',a),('test',b)]:
      d=d.assign(task=name,seed=seed,model=model,visibility=v,phase=phase,chosen=chosen);allrows.append(d)
 pd.concat(allrows).to_csv(ROOT/'trials.csv',index=False);pd.DataFrame(decisions).to_csv(ROOT/'decisions.csv',index=False);pd.DataFrame(splits,columns=['task','seed','row','role','feature_hash']).to_csv(ROOT/'splits.csv',index=False)
if __name__=='__main__':main()
