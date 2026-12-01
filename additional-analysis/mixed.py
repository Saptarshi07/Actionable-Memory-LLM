from core import *
import json
N=1536; lnN=math.log(N)
S=[15,9,10,11,2,1]  # per-lag base partitions (lag1..lag4)
SH={15:'F',9:'9',10:'10',11:'11',2:'CC',1:'-'}
def mixkey(combo):  # combo[i] = base for lag i+1
    Ls=[LAB[p] for p in combo]
    return lambda h: tuple(Ls[i][h[-1-i]] for i in range(4))
def bic(rows,kf):
    ce,nb=CE(rows,kf); return 2*N*ce+nb*lnN, ce, nb
# feature partitions
def cnt(f): return lambda h: sum(f(o) for o in h)
FEAT={
 '#CC in last 4': cnt(lambda o:o=='CC'),
 "#co-player C in last 4": cnt(lambda o:o[1]=='C'),
 "#own C in last 4": cnt(lambda o:o[0]=='C'),
 "co-player C − own C (cum. reciprocity)": lambda h: sum((o[1]=='C')-(o[0]=='C') for o in h),
 '#C total (majority)': lambda h: sum((o[0]=='C')+(o[1]=='C') for o in h),
 'Rounds since last CC': lambda h: next((i for i in range(4) if h[-1-i]=='CC'),4),
 'Any non-CC in last 4 (trigger)': lambda h: all(o=='CC' for o in h),
 'Last outcome × #CC in rounds 2–4': lambda h: (h[-1], sum(o=='CC' for o in h[:-1])),
 'Last outcome × rounds since earlier CC': lambda h:(h[-1], next((i for i in range(1,4) if h[-1-i]=='CC'),4)),
}
OUT={}
for m,mn in MODELS:
  for t,tn in TREAT:
    rows=load(m,t); d={}
    prod=[]
    for P in range(1,16):
      for k in range(1,5):
        b,ce,nb=bic(rows,prodkey(P,k)); prod.append((b,f"P{P}^{k}",nb,ce))
    prod.sort(); d['best_product']=prod[0]
    mix=[]
    for combo in itertools.product(S,repeat=4):
        b,ce,nb=bic(rows,mixkey(combo)); mix.append((b,'/'.join(SH[c] for c in combo),nb,ce))
    mix.sort(); d['best_mixed']=mix[0]; d['top3_mixed']=mix[:3]
    d['feat']={k:bic(rows,f) for k,f in FEAT.items()}
    # recency: MI of action with outcome at each single lag, and with CC-indicator at each lag
    ce0,_=CE(rows,lambda h:0)
    d['MI_full']=[ce0-CE(rows,(lambda i:lambda h:h[-1-i])(i))[0] for i in range(4)]
    d['MI_CC']=[ce0-CE(rows,(lambda i:lambda h:h[-1-i]=='CC')(i))[0] for i in range(4)]
    d['H0']=ce0
    OUT[f"{mn}|{tn}"]=d
    print(f"{mn:6}{tn:16} prod* {prod[0][1]:7} BIC {prod[0][0]:7.1f} | mixed* {mix[0][1]:12} ({mix[0][2]:3}b) BIC {mix[0][0]:7.1f} | MI lag1-4 "+' '.join(f"{x:.3f}" for x in d['MI_full'])+" | MI_CC "+' '.join(f"{x:.3f}" for x in d['MI_CC']))
json.dump(OUT,open('mixed.json','w'),default=list)
