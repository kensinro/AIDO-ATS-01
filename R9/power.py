import math,csv
from pathlib import Path
alpha=.05; beta=.2
# Fixed candidate-family certification: intersection-union (IUT) tests all four constraints;
# union over four candidates, not over constraints. Simultaneous bounds retain original 16.
def n_power(width,margin,k):
    return math.ceil(width**2/(2*margin**2)*(math.sqrt(math.log(k/alpha))+math.sqrt(math.log(4/beta)))**2)
def n_width(width,margin,k): return math.ceil(width**2*math.log(k/alpha)/(2*margin**2))
def eb_width(width,sd,n,k):
    return math.sqrt(2*sd**2*math.log(2*k/alpha)/n)+7*width*math.log(2*k/alpha)/(3*(n-1))
def eb_n(width,sd,margin,k):
    lo,hi=2,2
    while eb_width(width,sd,hi,k)>margin: hi*=2
    while lo<hi:
        m=(lo+hi)//2
        if eb_width(width,sd,m,k)<=margin: hi=m
        else: lo=m+1
    return lo
rows=[]
for name,w,m,sd in [('moderate',2,.02,.1),('severe',2,.05,.1),('reversal',1.75,.05,.1),('other_alerts',80,.1,.2)]:
    for k in (16,4):
        rows.append(dict(constraint=name,width=w,assumed_slack=m,assumed_sd=sd,multiplicity=k,hoeffding_width_n=n_width(w,m,k),hoeffding_joint_power_n=n_power(w,m,k),eb_width_n=eb_n(w,sd,m,k)))
with open(Path(__file__).with_name('planning.csv'),'w') as f:
    dw=csv.DictWriter(f,fieldnames=rows[0]);dw.writeheader();dw.writerows(rows)
for r in rows: print(r)
# boundary checks
for r in rows:
    n=r['hoeffding_joint_power_n']; w=r['width']; m=r['assumed_slack']; k=r['multiplicity'];
    required=w*(math.sqrt(math.log(k/alpha)/(2*n))+math.sqrt(math.log(4/beta)/(2*n)))
    assert required<=m and w*(math.sqrt(math.log(k/alpha)/(2*(n-1)))+math.sqrt(math.log(4/beta)/(2*(n-1))))>m
    n=r['eb_width_n']; assert eb_width(w,r['assumed_sd'],n,k)<=m and eb_width(w,r['assumed_sd'],n-1,k)>m
print('16 minimal-integer boundary assertions passed')
