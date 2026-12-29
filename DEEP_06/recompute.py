import math,sys,csv,json
from pathlib import Path
import pandas as pd
import numpy as np
r6,r9,r8=map(Path,sys.argv[1:4]);out=Path(__file__).resolve().parent
alpha=.05;beta=.2
def width_n(w,m,k):return math.ceil(w*w*math.log(k/alpha)/(2*m*m))
def power_n(w,m,k):return math.ceil(w*w/(2*m*m)*(math.sqrt(math.log(k/alpha))+math.sqrt(math.log(4/beta)))**2)
def eb(w,sd,n,k):return math.sqrt(2*sd*sd*math.log(2*k/alpha)/n)+7*w*math.log(2*k/alpha)/(3*(n-1))
def eb_n(w,sd,m,k):
 lo=hi=2
 while eb(w,sd,hi,k)>m:hi*=2
 while lo<hi:
  mid=(lo+hi)//2
  if eb(w,sd,mid,k)<=m:hi=mid
  else:lo=mid+1
 return lo
def row(name,w,m,sd,k):
 n=width_n(w,m,k);p=power_n(w,m,k);e=eb_n(w,sd,m,k)
 assert w*math.sqrt(math.log(k/alpha)/(2*n))<=m and w*math.sqrt(math.log(k/alpha)/(2*(n-1)))>m
 assert w*(math.sqrt(math.log(k/alpha)/(2*p))+math.sqrt(math.log(4/beta)/(2*p)))<=m and w*(math.sqrt(math.log(k/alpha)/(2*(p-1)))+math.sqrt(math.log(4/beta)/(2*(p-1))))>m
 assert eb(w,sd,e,k)<=m and eb(w,sd,e-1,k)>m
 return dict(scope=name,width=w,assumed_slack=m,assumed_sd=sd,multiplicity=k,hoeffding_width_n=n,hoeffding_joint_power_n=p,eb_width_n=e)
orig=pd.read_csv(r9/'planning.csv');replay=pd.DataFrame([row(r.constraint,r.width,r.assumed_slack,r.assumed_sd,r.multiplicity) for r in orig.itertuples()]);assert replay[['hoeffding_width_n','hoeffding_joint_power_n','eb_width_n']].equals(orig[['hoeffding_width_n','hoeffding_joint_power_n','eb_width_n']])
# R6 scope only: per query at most one unattributed alert, original quota prefix retained.
d=pd.read_csv(r6/'trials.csv');K=['task','seed','model','visibility','phase','fault','severity','rate','rep']
assert len(d)==11520 and not d.duplicated(K+['quota']).any()
b=d[d.quota==20][K+['query_ids','other']].rename(columns={'query_ids':'base_ids','other':'base_other'})
p=d.merge(b,on=K,validate='many_to_one')
p['ids']=p.query_ids.map(lambda x:list(map(int,x.split(';'))));p['bid']=p.base_ids.map(lambda x:list(map(int,x.split(';'))));p['displaced']=[len(set(b)-set(a)) for a,b in zip(p.ids,p.bid)]
p['paired_delta']=p.other-p.base_other
assert all(len(set(a))==len(set(b))==20 for a,b in zip(p.ids,p.bid))
assert all(a[:q]==b[:q] for a,b,q in zip(p.ids,p.bid,p.quota))
assert p.other.between(0,20).all() and (abs(p.paired_delta)<=p.displaced).all() and (p.displaced<=20-p.quota).all()
z=p.groupby(['phase','quota']).agg(n=('paired_delta','size'),observed_alert_min=('other','min'),observed_alert_max=('other','max'),observed_delta_min=('paired_delta','min'),observed_delta_max=('paired_delta','max'),max_displacement=('displaced','max')).reset_index()
print('Verified R6 paired query prefix and bounded differences:');print(z.to_string(index=False))
rows=[]
for k in (16,4,96,24):
 for name,w in [('general_R8_contract',80),('R6_q0',40),('R6_q5',30),('R6_q10',20),('R6_q15',10)]:
  rows.append(row(name,w,.1,.2,k))
planning=pd.DataFrame(rows);print(planning.to_string(index=False))
replay.to_csv(out/'original_planning_replay.csv',index=False);planning.to_csv(out/'other_alert_planning.csv',index=False);z.to_csv(out/'r6_support_checks.csv',index=False)
p[K+['quota','other','base_other','displaced','paired_delta']].to_csv(out/'paired_support_records.csv',index=False)
