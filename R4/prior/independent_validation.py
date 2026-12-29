"""R8-R3 locked independent evaluation; no inspection of historical outer outcomes during fitting."""
import numpy as np, pandas as pd, hashlib, sys, time
from pathlib import Path
from sklearn.datasets import load_wine, make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(Path(__file__).parent/'source'))
from dual import audit as historical_audit
OUT=Path(__file__).parent
SEEDS=(29011,29012)
METHODS=('static','conditional_conflict','expected_loss','uncertainty','random')
BUDGET=20

def bins(p):return np.digitize(abs(p-.5),[.25,.4,.49])
def fit_risk(pc,yc,gc):
    err=np.where(yc==1,1-pc,pc); sev=(err>=.9).astype(float)+(err>=.999).astype(float)
    b=bins(pc); risk=np.array([(1+(err[b==i]>=.9).sum())/(2+(b==i).sum()) for i in range(4)])
    # Conditional empirical loss: group-by-confidence, shrink to marginal with fixed strength 12.
    global_loss=(1+sev.sum())/(2+len(sev)); value=np.empty((2,4))
    for group in (0,1):
        for j in range(4):
            sel=(gc==group)&(b==j); n=sel.sum()
            value[group,j]=(sev[sel].sum()+12*global_loss)/(n+12)
    return risk,value

def audit_new(p,obs,g,loss,query,method,rng,budget=BUDGET):
    invalid=~np.isfinite(p)|(p<0)|(p>1); valid=np.where(invalid,.5,p)
    visible=np.isfinite(obs); conflict=visible&(np.where(obs==1,1-valid,valid)>=.9-1e-12)
    if method=='expected_loss': score=loss[g,bins(valid)]+.12*visible+.65*conflict
    elif method=='uncertainty': score=1-2*np.abs(valid-.5)+.12*visible+.65*conflict
    else: score=np.zeros(len(p))
    tie=np.empty(len(p)); order=rng.permutation(len(p)); tie[order]=np.arange(len(p))*1e-10
    chosen=[]; flags=[(int(i),'invalid',0) for i in np.flatnonzero(invalid)]; available=~invalid
    for step in range(1,min(budget,int(available.sum()))+1):
        if method=='random': chosen_i=int(rng.choice(np.flatnonzero(available)))
        else: chosen_i=int(np.argmax(np.where(available,score-tie,-np.inf)))
        available[chosen_i]=False; y=query(chosen_i); chosen.append(chosen_i)
        if visible[chosen_i] and obs[chosen_i]!=y:flags.append((chosen_i,'label',step))
        if (p[chosen_i] if y==0 else 1-p[chosen_i])>=.9-1e-12:flags.append((chosen_i,'prediction',step))
    return flags,chosen

def main():
    data=[];X,y=load_wine(return_X_y=True);data.append(('wine_unseen',(X,(y==2).astype(int))))
    for j in (0,1):
        X,y=make_classification(n_samples=800,n_features=20,n_informative=6,n_redundant=4,weights=[.65,.35] if j==0 else [.85,.15],flip_y=.04 if j==0 else .1,class_sep=1.0 if j==0 else .6,random_state=72231+j)
        data.append((f'synthetic_unseen_{j}',(X,y)))
    historic=set(pd.read_csv(OUT/'source'/'splits.csv').dataset.unique()); assert all(name not in historic for name,_ in data)
    rows=[];split_rows=[]; natural=[]
    for dataset,(X,y) in data:
      for seed in SEEDS:
        train,hold=train_test_split(np.arange(len(y)),test_size=.5,stratify=y,random_state=seed)
        cal,test=train_test_split(hold,test_size=.5,stratify=y[hold],random_state=seed+31)
        for role,ids in [('train',train),('cal',cal),('test',test)]: split_rows.extend((dataset,seed,int(i),role) for i in ids)
        assert len(set(train)&set(cal))==len(set(train)&set(test))==len(set(cal)&set(test))==0
        gc=(X[cal,0]>np.median(X[train,0])).astype(int)
        g=(X[test,0]>np.median(X[train,0])).astype(int); yy=y[test]
        for model,est in [('tree',DecisionTreeClassifier(random_state=seed)),('knn',make_pipeline(StandardScaler(),KNeighborsClassifier(n_neighbors=5))),('lr',make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)))]:
            est.fit(X[train],y[train]);pc=est.predict_proba(X[cal])[:,1];p0=est.predict_proba(X[test])[:,1]
            risk,loss=fit_risk(pc,y[cal],gc)
            natural.append((dataset,seed,model,int(((p0==0)|(p0==1)).sum()),int((np.where(yy==1,1-p0,p0)>=.9).sum())))
            for visibility in (.2,1.):
              for f,sv in [('clean',0),('prediction',.9),('prediction',.999),('label',1)]:
               for rep in range(4):
                rng=np.random.default_rng(np.random.SeedSequence([777,seed,len(y),len(model),int(visibility*10),int(sv*1000),rep]))
                p=p0.copy();obs=yy.astype(float);mask=rng.random(len(yy))<visibility
                eligible=np.arange(len(yy))
                if f=='prediction':eligible=eligible[np.where(yy==1,p0,1-p0)>.5]
                k=0 if f=='clean' else max(1,round(.05*len(yy)))
                if k>len(eligible):continue
                ix=rng.choice(eligible,k,replace=False) if k else np.array([],dtype=int)
                if f=='prediction':p[ix]=np.where(yy[ix]==0,sv,1-sv)
                if f=='label':obs[ix]=1-obs[ix]
                obs[~mask]=np.nan
                truth={(int(i),f) for i in ix}
                for method in METHODS:
                    calls=[]
                    def query(i):calls.append(i);return int(yy[i])
                    rr=np.random.default_rng(np.random.SeedSequence([999,seed,len(y),len(model),int(visibility*10),int(sv*1000),rep]))
                    start=time.perf_counter_ns()
                    if method in ('static','conditional_conflict'): flags,chosen=historical_audit(p,obs,g,risk,query,method if method=='conditional_conflict' else 'dual0',rr,BUDGET)
                    else: flags,chosen=audit_new(p,obs,g,loss,query,method,rr)
                    runtime=time.perf_counter_ns()-start
                    assert calls==chosen and len(chosen)==len(set(chosen)) and len(chosen)<=BUDGET
                    found={(i,typ) for i,typ,_ in flags};hits=len(truth&found)
                    natural_pred=sum(typ=='prediction' and (i,'prediction') not in truth for i,typ,_ in flags)
                    rows.append(dict(dataset=dataset,seed=seed,model=model,visibility=visibility,fault=f,severity=sv,rep=rep,method=method,k=k,hits=hits,coverage=hits/k if k else np.nan,prediction_alerts=natural_pred,other_alerts=len(found-truth),queries=len(chosen),scans=len(p),runtime_ns=runtime,visible_faults=int(mask[ix].sum()),fault_row_ids=';'.join(map(str,ix))))
    df=pd.DataFrame(rows);df.to_csv(OUT/'independent_trials.csv',index=False)
    pd.DataFrame(split_rows,columns=['dataset','seed','row','role']).to_csv(OUT/'independent_splits.csv',index=False)
    pd.DataFrame(natural,columns=['dataset','seed','model','exact_endpoints','natural_severe_errors']).to_csv(OUT/'natural_summary.csv',index=False)
    summary=df.groupby(['fault','severity','visibility','method']).agg(trials=('hits','size'),faults=('k','sum'),hits=('hits','sum'),other_alert_rate=('other_alerts','mean'),queries=('queries','mean'),scans=('scans','mean'),runtime_ms=('runtime_ns',lambda v:v.mean()/1e6)).reset_index();summary['coverage']=summary.hits/summary.faults.replace(0,np.nan);summary.to_csv(OUT/'independent_summary.csv',index=False)
    print('rows',len(df),'independent tasks',list(n for n,_ in data),'unique splits',len(split_rows));print(summary[summary.fault=='prediction'].to_string(index=False))
if __name__=='__main__':main()
