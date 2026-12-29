"""Isolated shadow gate. Equal-weight independent cluster estimand; not R6 pooled coverage.
Only valid under independent identically distributed cluster sampling and fixed policy family,
pre-specified bounds and honest calibration. Never infer independence from identifiers.
"""
import math
from dataclasses import dataclass
from statistics import fmean
Q=(0,5,10,15,20)
BASE=20
ALPHA=.05
MIN_CLUSTERS=30  # engineering floor, not a power guarantee
@dataclass(frozen=True)
class Record:
    cluster:str; quota:int; phase:str
    moderate_hits:int; moderate_n:int; severe_hits:int; severe_n:int
    reversals:int; pairs:int; other:float; utility:float

def select(records, *, independence_attested=False):
    def fallback(reason): return dict(quota=BASE,status='ABSTAIN',reason=reason,bounds={})
    if not independence_attested: return fallback('independence not established')
    by={}
    for r in records:
        if r.phase!='selection': return fallback('non-calibration record')
        if not r.cluster or r.quota not in Q or (r.cluster,r.quota) in by: return fallback('invalid or duplicate key')
        counts=(r.moderate_hits,r.moderate_n,r.severe_hits,r.severe_n,r.reversals,r.pairs)
        if any(type(x) is not int for x in counts): return fallback('invalid count type')
        if not (0<=r.moderate_hits<=r.moderate_n and 0<=r.severe_hits<=r.severe_n and 0<=r.reversals<=r.pairs and 0<=r.other<=40 and 0<=r.utility<=60): return fallback('invalid metric')
        by[r.cluster,r.quota]=r
    ids=sorted({c for c,q in by}); n=len(ids)
    if n<MIN_CLUSTERS: return fallback('insufficient clusters')
    if len(by)!=n*len(Q): return fallback('incomplete candidate grid')
    # All four margins >=0; per cluster reversal margin normalized by paired opportunities,
    # equivalent to relative reduction of mean reversal rates, not mean relative reductions.
    # Bounds widths: paired coverage differences 2, reversal margin 1.75, other difference 80.
    widths=(2,2,1.75,80); factor=math.sqrt(math.log(4*(len(Q)-1)/ALPHA)/(2*n))
    bounds={}; eligible=[]
    for q in Q[:-1]:
        margins=[]; utilities=[]
        for c in ids:
            a,b=by[c,q],by[c,BASE]
            if (a.moderate_n,a.severe_n,a.pairs)!=(b.moderate_n,b.severe_n,b.pairs): return fallback('unpaired denominators')
            if min(b.moderate_n,b.severe_n,b.pairs)<=0: return fallback('undefined denominator')
            margins.append(((a.moderate_hits-b.moderate_hits)/b.moderate_n+.02,(a.severe_hits-b.severe_hits)/b.severe_n-.05,(.75*b.reversals-a.reversals)/b.pairs,.1+b.other-a.other))
            utilities.append(a.utility-b.utility)
        if not any(by[c,BASE].reversals for c in ids): return fallback('zero baseline reversals')
        lower=[fmean(m[i] for m in margins)-widths[i]*factor for i in range(4)]
        bounds[q]=lower
        if min(lower)>=0: eligible.append((fmean(utilities),q))
    if not eligible: return dict(quota=BASE,status='ABSTAIN',reason='no simultaneous certificate',bounds=bounds)
    return dict(quota=max(eligible)[1],status='CANDIDATE_CERTIFIED_CONDITIONAL',reason='all four lower bounds nonnegative',bounds=bounds)
