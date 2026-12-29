"""Historical diagnostic only; does not inspect outer rows for selection."""
import sys,json
from pathlib import Path
import pandas as pd
from gate import Record,select,Q

def adapt(d):
    out=[]
    for (task,q),g in d.groupby(['task','quota']):
        p=g[g.fault=='prediction']; m=p[p.severity==.9]; s=p[p.severity==.999]
        z=p.pivot(index=['seed','rate','rep'],columns='severity',values='hits')
        out.append(Record(task,int(q),'selection',int(m.hits.sum()),int(m.k.sum()),int(s.hits.sum()),int(s.k.sum()),int((z[.999]<z[.9]).sum()),len(z),float(g.other.mean()),float(g.utility.mean())))
    return out

def main(path):
    d=pd.read_csv(path); d=d[d.phase=='selection']; out=[]
    for (model,vis),g in d.groupby(['model','visibility']):
        r=adapt(g); assert len(r)==20; assert len({a.cluster for a in r})==4
        a=select(r); b=select(r,independence_attested=True)
        assert a['quota']==b['quota']==20 and b['reason']=='insufficient clusters'
        out.append(dict(model=model,visibility=vis,clusters=4,records=len(r),actual=a,counterfactual_attestation=b))
    print(json.dumps(out,indent=2))
if __name__=='__main__':main(sys.argv[1])
