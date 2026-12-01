from core import *
import random, json
N=1536; lnN=math.log(N)
def cv_loss(rows,keyf,folds=8,seeds=(0,1,2,3,4)):
    hs=sorted(set(h for h,_ in rows)); tot=0
    for sd in seeds:
        rnd=random.Random(sd); hh=hs[:]; rnd.shuffle(hh)
        fold={h:i%folds for i,h in enumerate(hh)}
        for f in range(folds):
            c=collections.defaultdict(lambda:[0,0])
            for h,a in rows:
                if fold[h]!=f: c[keyf(h)][a]+=1
            for h,a in rows:
                if fold[h]==f:
                    n0,n1=c[keyf(h)]; p=( (n1 if a else n0)+0.5)/(n0+n1+1)
                    tot-=math.log(p)
    return tot/len(rows)/len(seeds)
res={}
for m,mn in MODELS:
  for t,tn in TREAT:
    rows=load(m,t); out=[]
    for P in range(1,16):
      for k in range(0,5):
        if k==0 and P!=1: continue
        kf=prodkey(P,k) if k>0 else (lambda h:0)
        ce,nb=CE(rows,kf)
        out.append(dict(P=P,k=k,CE=ce,blocks=nb,BIC=2*N*ce+nb*lnN,AIC=2*N*ce+2*nb,CV=cv_loss(rows,kf)))
    res[(mn,tn)]=out
json.dump({f"{a}|{b}":v for (a,b),v in res.items()},open('bic.json','w'))
for (mn,tn),out in res.items():
    bb=min(out,key=lambda r:r['BIC']); ba=min(out,key=lambda r:r['AIC']); bc=min(out,key=lambda r:r['CV'])
    # best by BIC within fixed k=4, and CC-iso vs its refinements
    def g(P,k): return next(r for r in out if r['P']==P and r['k']==k)
    print(f"{mn:6} {tn:15} BIC* P{bb['P']}^{bb['k']}({bb['blocks']}b) | AIC* P{ba['P']}^{ba['k']} | CV* P{bc['P']}^{bc['k']} CV={bc['CV']:.3f} | CV full^4={g(15,4)['CV']:.3f} CCiso^4={g(2,4)['CV']:.3f}")
