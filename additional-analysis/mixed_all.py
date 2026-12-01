from core import *
import numpy as np, json
N=1536; lnN=math.log(N)
OI={o:i for i,o in enumerate(OUT)}
def run(rows):
    H=np.array([[OI[o] for o in h] for h,_ in rows])  # col 3 = lag1
    A=np.array([a for _,a in rows])
    lab=np.array([[LAB[p][o] for o in OUT] for p in range(1,16)])  # 15x4
    lagcols=[H[:,3-i] for i in range(4)]
    # precompute label per (partition, lag)
    L=[[lab[p][lagcols[i]] for p in range(15)] for i in range(4)]
    best=[]
    for c in itertools.product(range(15),repeat=4):
        key=L[0][c[0]]*64+L[1][c[1]]*16+L[2][c[2]]*4+L[3][c[3]]
        n1=np.bincount(key,weights=A,minlength=256); n=np.bincount(key,minlength=256)
        m=n>0; n1=n1[m]; n=n[m]; n0=n-n1
        with np.errstate(divide='ignore',invalid='ignore'):
            ll=np.nansum(n1*np.log(n1/n))+np.nansum(n0*np.log(n0/n))
        best.append((-2*ll+m.sum()*lnN, c, int(m.sum())))
    best.sort(key=lambda x:x[0]); return best
SH={15:'F',1:'-',2:'CC'}
res={}
for mm,mn in MODELS:
  for t,tn in TREAT:
    b=run(load(mm,t))
    top=[(round(x[0],1),'/'.join(SH.get(p+1,str(p+1)) for p in x[1]),x[2]) for x in b[:5]]
    res[f"{mn}|{tn}"]=top
    print(f"{mn:6}{tn:16}", top[:3])
json.dump(res,open('mixed_all.json','w'))
