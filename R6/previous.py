import numpy as np,pandas as pd,sys,hashlib,time
from pathlib import Path
from sklearn.datasets import make_classification,make_moons,make_circles
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error
ROOT=Path(__file__).parent
sys.path.insert(0,str(ROOT/'prior'));from independent_validation import fit_risk,audit_new,bins
from dual import audit
# Fixed before outer evaluation; severity utility 1 for >=.9 and additional 1 for >=.999, label repair 1. Cost=1.
# Calibration intervention mixture, independent of outer fault type and prevalence.
def features(p,o):
 v=np.isfinite(o);return np.column_stack([p,abs(p-.5),v,np.where(v,o,.5),v&(np.where(o==1,1-p,p)>=.9-1e-12)])
def utility(p,o,y):
 e=np.where(y==1,1-p,p);return (e>=.9-1e-12).astype(float)+(e>=.999-1e-12).astype(float)+(np.isfinite(o)&(o!=y))
def inject(p,y,vis,f,sv,rate,rng):
 p=p.copy();o=y.astype(float);mask=rng.random(len(y))<vis;k=0 if f=='clean' else max(1,round(rate*len(y)))
 elig=np.flatnonzero(np.where(y==1,p,1-p)>.5) if f=='prediction' else np.arange(len(y));k=min(k,len(elig));ix=rng.choice(elig,k,replace=False)
 if f=='prediction':p[ix]=np.where(y[ix]==0,sv,1-sv)
 if f=='label':o[ix]=1-o[ix]
 o[~mask]=np.nan;return p,o,ix

def run():
 data=[('R5_moons',make_moons(n_samples=1000,noise=.28,random_state=97101)),('R5_circles',make_circles(n_samples=1000,noise=.20,factor=.45,random_state=97102))]
 for j in range(2):data.append((f'R5_shift_{j}',make_classification(n_samples=1000,n_features=24,n_informative=7,n_redundant=5,weights=[.65,.35] if j==0 else [.9,.1],class_sep=[.8,.5][j],flip_y=[.05,.12][j],random_state=97103+j)))
 rows=[]; traces=[]; splits=[]; calrows=[]
 for name,(X,y) in data:
  for seed in (58201,58202):
   tr,h=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=seed);ca,te=train_test_split(h,test_size=.5,stratify=y[h],random_state=seed+1)
   assert not(set(tr)&set(ca) or set(tr)&set(te) or set(ca)&set(te))
   splits.extend((name,seed,int(i),role) for role,ids in [('train',tr),('cal',ca),('test',te)] for i in ids)
   gc=(X[ca,0]>np.median(X[tr,0])).astype(int);g=(X[te,0]>np.median(X[tr,0])).astype(int)
   for model,est in [('tree',DecisionTreeClassifier(random_state=seed)),('knn',make_pipeline(StandardScaler(),KNeighborsClassifier(5))),('lr',make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)))]:
    est.fit(X[tr],y[tr]);pc=est.predict_proba(X[ca])[:,1];p0=est.predict_proba(X[te])[:,1];risk,loss=fit_risk(pc,y[ca],gc)
    # Only calibration rows; mixed interventions and visibility, fixed model hyperparameters.
    xx=[];zz=[];rng=np.random.default_rng(seed+550)
    for v in (.2,1.):
     for f,s in [('clean',0),('prediction',.9),('prediction',.999),('label',1)]:
      for rep in range(8):
       p,o,_=inject(pc,y[ca],v,f,s,.05,rng);xx.append(features(p,o));zz.append(utility(p,o,y[ca]))
    reg=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,min_samples_leaf=30,l2_regularization=5,random_state=seed).fit(np.vstack(xx),np.concatenate(zz))
    for v in (.2,1.):
     for f,s in [('clean',0),('prediction',.9),('prediction',.999),('label',1)]:
      for rate in (.02,.10):
       for rep in range(3):
        rng=np.random.default_rng(np.random.SeedSequence([seed,int(v*10),int(rate*100),rep]));p,o,ix=inject(p0,y[te],v,f,s,rate,rng);truth=set(ix);u=utility(p,o,y[te]);score=np.maximum(0,reg.predict(features(p,o)));selected={};flagsmap={}
        for m in ('static','conditional_conflict','expected_loss','uncertainty','random','recoverable','protected10','protected15'):
         rr=np.random.default_rng(seed+rep+900);calls=[]
         def query(i):calls.append(i);return int(y[te][i])
         t=time.perf_counter_ns()
         if m in ('static','conditional_conflict'):flags,q=audit(p,o,g,risk,query,'dual0' if m=='static' else m,rr,20)
         elif m in ('recoverable','protected10','protected15'):
          order=rr.permutation(len(p));tie=np.empty(len(p));tie[order]=np.arange(len(p))*1e-10;q=np.argsort(-(score-tie))[:20].tolist();flags=[]
          if m!='recoverable':
           quota=int(m[9:]); baseline,_q=audit(p,o,g,risk,lambda i: 0,'dual0',np.random.default_rng(seed+rep+900),20); keep=_q[:quota];q=keep+[i for i in np.argsort(-(score-tie)) if i not in keep][:20-quota]
          for step,i in enumerate(q,1):
           yy=query(i)
           if np.isfinite(o[i]) and o[i]!=yy:flags.append((i,'label',step))
           if (p[i] if yy==0 else 1-p[i])>=.9-1e-12:flags.append((i,'prediction',step))
         else:flags,q=audit_new(p,o,g,loss,query,m,rr)
         elapsed=time.perf_counter_ns()-t;assert calls==q and len(set(q))==len(q)==20
         hit={i for i,typ,_ in flags if typ==f and i in truth};selected[m]=set(q);flagsmap[m]=hit
         rows.append(dict(task=name,seed=seed,model=model,visibility=v,fault=f,severity=s,rate=rate,rep=rep,method=m,k=len(ix),hits=len(hit),utility=u[q].sum(),available_utility=u.sum(),queries=len(q),scans=len(p),other_alerts=sum(not(i in truth and typ==f) for i,typ,_ in flags),runtime_ns=elapsed,score_mse=mean_squared_error(u,score) if m=='recoverable' else np.nan))
         traces.extend((name,seed,model,v,f,s,rate,rep,m,step,int(te[i]),int(i in truth),float(u[i]),int(np.isfinite(o[i]))) for step,i in enumerate(q,1))
        for m in ('conditional_conflict','recoverable','protected10','protected15'):
         drop=selected['static']-selected[m];add=selected[m]-selected['static'];assert len(drop)==len(add);calrows.append((name,seed,model,v,f,s,rate,rep,m,len(drop),sum(i in truth for i in drop),sum(i in truth for i in add),sum(u[i] for i in drop),sum(u[i] for i in add),len(flagsmap['static']-flagsmap[m]),len(flagsmap[m]-flagsmap['static'])))
 df=pd.DataFrame(rows);df.to_csv(ROOT/'trials.csv',index=False);pd.DataFrame(traces,columns='task seed model visibility fault severity rate rep method step row injected utility visible'.split()).to_csv(ROOT/'query_trace.csv',index=False);pd.DataFrame(splits,columns=['task','seed','row','role']).to_csv(ROOT/'splits.csv',index=False);pd.DataFrame(calrows,columns='task seed model visibility fault severity rate rep method displaced dropped_fault added_fault dropped_utility added_utility lost_hits gained_hits'.split()).to_csv(ROOT/'displacement.csv',index=False)
 a=df.groupby(['fault','severity','visibility','method']).agg(k=('k','sum'),hits=('hits','sum'),utility=('utility','mean'),other_alerts=('other_alerts','mean'),queries=('queries','mean')).reset_index();a['coverage']=a.hits/a.k.replace(0,np.nan);a.to_csv(ROOT/'summary.csv',index=False);print(a[a.fault=='prediction'].to_string(index=False));print('rows',len(df),'trace',len(traces));print(df.groupby('method').utility.mean())
if __name__=='__main__':run()
