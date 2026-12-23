import sys, numpy as np
from math import sqrt
from statistics import NormalDist
rng=np.random.default_rng(int(sys.argv[1])); z=NormalDist().inv_cdf
def auc(p,n):
    d=p[...,:,None]-n[...,None,:]; return (d>0).mean((-1,-2))
def run(a,b,rho=.5,n=24,sims=200,B=300):
    ds,de=sqrt(2)*z(a),sqrt(2)*z(b); out=dict(worse=0,fine=0,open=0)
    for _ in range(sims):
        D=0; pt=0
        for half in (0,1):
            s=rng.normal(size=(2,n)); e=rho*s+sqrt(1-rho**2)*rng.normal(size=(2,n)); sp,sn,ep,en=s[0]+ds,s[1],e[0]+de,e[1]
            i=rng.integers(0,n,(B,n)); D=D+(auc(sp[i],sn[i])-auc(ep[i],en[i]))/2; pt+=(auc(sp,sn)-auc(ep,en))/2
        lo,hi=np.percentile(D,[2.5,97.5]); out['worse' if lo>0 and pt>=.05 else 'fine' if hi<.05 else 'open']+=1
    return {k:round(100*v/sims) for k,v in out.items()}
for c in sys.argv[2:]:
    a,b=map(float,c.split(',')); print('two halves of 24, stop',a,'end',b,run(a,b),flush=True)
