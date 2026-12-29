import numpy as np

def audit(p,obs,g,risk,query,method,rng,budget=20):
    p,obs,g,risk=map(np.asarray,(p,obs,g,risk))
    if p.ndim!=1 or obs.shape!=p.shape or g.shape!=p.shape or risk.shape!=(4,): raise ValueError('shape')
    if not np.isin(g,[0,1]).all() or not np.isfinite(risk).all() or not ((risk>=0)&(risk<=1)).all(): raise ValueError('group/risk domain')
    if not (np.isnan(obs)|np.isin(obs,[0,1])).all(): raise ValueError('observed label domain')
    if not isinstance(budget,(int,np.integer)) or budget<0: raise ValueError('budget')
    invalid=~np.isfinite(p)|(p<0)|(p>1); vis=~np.isnan(obs)
    safe=np.where(invalid,.5,p); confidence=abs(safe-.5); b=np.digitize(confidence,[.25,.4,.49]); conflict=vis&(np.where(obs==1,1-safe,safe)>=.9-1e-12)
    base=risk[b]+.12*vis+.65*conflict
    protect=2*confidence+.12*vis+.65*conflict
    w=-np.log(np.maximum(1-np.maximum(safe,1-safe),.001))/np.log(1000)
    if method=='loss_weighted': base=risk[b]*w+.12*vis+.65*conflict
    elif method.startswith('conditional_'):
        alpha={'conditional_global':vis.mean(),'conditional_row':vis.astype(float),'conditional_conflict':conflict.astype(float),'conditional_blend':.5*vis.astype(float)}[method]
        base=risk[b]*(1-alpha+alpha*w)+.12*vis+.65*conflict
    elif method=='additive': base=base+.1*w*vis
    elif method not in ('dual0','dual2','dual5','dual10'): raise ValueError('method')
    quota=int(method[4:]) if method.startswith('dual') else 0
    order=rng.permutation(len(p)); tie=np.empty(len(p)); tie[order]=np.arange(len(p))*1e-10
    available=~invalid; flags=[(int(i),'invalid',0) for i in np.flatnonzero(invalid)]; q=[]
    for step in range(1,min(budget,int(available.sum()))+1):
        score=protect if step*quota//20>(step-1)*quota//20 else base
        i=int(np.argmax(np.where(available,score-tie,-np.inf))); available[i]=False; y=query(i)
        if not np.isscalar(y) or y not in (0,1): raise ValueError('trusted label domain')
        q.append(i)
        if vis[i] and obs[i]!=y: flags.append((i,'label',step))
        if (p[i] if y==0 else 1-p[i])>=.9-1e-12: flags.append((i,'prediction',step))
    return flags,q

def completion(n_valid,queries):
    return 'EXHAUSTED' if queries==n_valid else 'BUDGET_LIMITED_UNRESOLVED'
