from core import *
import numpy as np, json
OI={o:i for i,o in enumerate(OUT)}
states=list(itertools.product(OUT,repeat=4))  # oldest..newest
SI={s:i for i,s in enumerate(states)}
def sigma(rows):
    c=collections.defaultdict(lambda:[0,0])
    for h,a in rows: c[h][a]+=1
    return {h:v[1]/(v[0]+v[1]) for h,v in c.items()}
def sw(s): return tuple(o[::-1] for o in s)
def stationary(s1,s2,eps):
    T=np.zeros((256,256))
    for s in states:
        q1=(1-eps)*s1[s]+eps*(1-s1[s]); q2=(1-eps)*s2[sw(s)]+eps*(1-s2[sw(s)])
        for a,pa in (('C',q1),('D',1-q1)):
            for b,pb in (('C',q2),('D',1-q2)):
                T[SI[s],SI[s[1:]+(a+b,)]]+=pa*pb
    w,v=np.linalg.eig(T.T); i=np.argmin(abs(w-1)); pi=np.real(v[:,i]); pi/=pi.sum()
    return pi
res={}
SIG={(mn,tn):sigma(load(m,t)) for m,mn in MODELS for t,tn in TREAT}
for (mn,tn),sg in SIG.items():
    r={}
    for eps in (0.001,0.01,0.05):
        pi=stationary(sg,sg,eps)
        last=collections.Counter()
        for s,p in zip(states,pi): last[s[-1]]+=p
        allcc=pi[SI[('CC',)*4]]; alldd=pi[SI[('DD',)*4]]
        srt=np.sort(pi)[::-1]; n90=int(np.searchsorted(np.cumsum(srt),0.9)+1)
        # blocks of CC-isolating^4 (16 blocks) needed for 90%
        bl=collections.Counter()
        for s,p in zip(states,pi): bl[tuple(o=='CC' for o in s)]+=p
        bs=sorted(bl.values(),reverse=True); nb90=int(np.searchsorted(np.cumsum(bs),0.9)+1)
        top=sorted(zip(pi,states),reverse=True)[:3]
        r[eps]=dict(coop=last['CC']+(last['CD']+last['DC'])/2,last={o:last[o] for o in OUT},allCC=allcc,allDD=alldd,n90=n90,nb90=nb90,
                    top=[(round(float(p),3),'·'.join(s)) for p,s in top])
    res[f"{mn}|{tn}"]=r
    x=r[0.01]
    print(f"{mn:6}{tn:16} coop {x['coop']:.2f} CC4 {x['allCC']:.2f} DD4 {x['allDD']:.2f} last "+' '.join(f"{o}:{x['last'][o]:.2f}" for o in OUT)+f" | #hist90 {x['n90']:3} #CCblk90 {x['nb90']:2} | eps.05 CC4 {r[0.05]['allCC']:.2f} DD4 {r[0.05]['allDD']:.2f} hist90 {r[0.05]['n90']}")
json.dump(res,open('stat.json','w'),default=float)
# determinism check
print()
for m,mn in MODELS:
    v=[]
    for t,tn in TREAT:
        sg=sigma(load(m,t)); v.append(sum(0<p<1 for p in sg.values())/256)
    print(mn,'frac histories with non-unanimous replies:',' '.join(f"{x:.2f}" for x in v))
