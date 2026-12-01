import json, math, itertools, collections, os
ROOT="/mnt/user-data/uploads/final submission"
MODELS=[("claude-sonnet-4-6","Claude"),("gpt-4o-temp0","GPT-4"),("gpt-5.6-sol","GPT-5"),("llama-4-maverick","Llama")]
TREAT=[("original-first","Baseline"),("interchange-LR","Interchange L/R"),("reverse-history","Reverse order"),("alternation","Alternation"),("donation","Donation")]
OUT=['CC','CD','DC','DD']
# Table 1 partitions as block-id per outcome
P1={1:[[ 'CC','CD','DC','DD']],2:[['CC'],['CD','DC','DD']],3:[['CC','CD'],['DC','DD']],4:[['CC','CD','DC'],['DD']],
5:[['CC','CD','DD'],['DC']],6:[['CC','DC'],['CD','DD']],7:[['CC','DC','DD'],['CD']],8:[['CC','DD'],['CD','DC']],
9:[['CC'],['CD'],['DC','DD']],10:[['CC'],['CD','DC'],['DD']],11:[['CC'],['CD','DD'],['DC']],12:[['CC','CD'],['DC'],['DD']],
13:[['CC','DC'],['CD'],['DD']],14:[['CC','DD'],['CD'],['DC']],15:[['CC'],['CD'],['DC'],['DD']]}
NAME={1:'Trivial',2:'CC-isolating',3:'Self-reactive',4:'DD-isolating',5:'DC-isolating',6:'Reactive',7:'CD-isolating',
8:'Agree-disagree',9:'CC&CD-isolating',10:'Counting',11:'CC&DC-isolating',12:'Self-reactive ref.',13:'Reactive ref.',14:'Agree-disagree ref.',15:'Full P0'}
def lab(P): return {o:i for i,b in enumerate(P1[P]) for o in b}
LAB={p:lab(p) for p in P1}
def load(model,treat,coop='L',chron=True,swap_pair=False):
    d=json.load(open(f"{ROOT}/{model}/{treat}/data_llm_H4_T00_norev_words.json"))
    rows=[]
    for x in d:
        h=[tuple(r) for r in x['history']]
        if not chron: h=h[::-1]
        if swap_pair: h=[(b,a) for a,b in h]
        # h[-1] = most recent round
        hh=tuple(('C' if a==coop else 'D')+('C' if b==coop else 'D') for a,b in h)
        rows.append((hh, 1 if x['action_next']==coop else 0))
    return rows
def CE(rows,keyf):
    c=collections.defaultdict(lambda:[0,0])
    for h,a in rows: c[keyf(h)][a]+=1
    s=0.0
    for n0,n1 in c.values():
        n=n0+n1
        for m in (n0,n1):
            if m: s-= m*math.log(m/n)
    return s/len(rows), len(c)
def prodkey(P,k): L=LAB[P]; return lambda h: tuple(L[o] for o in h[len(h)-k:])
def meandiff(rows,P):
    return sum(CE(rows,prodkey(P,k))[0]-CE(rows,prodkey(15,k))[0] for k in range(1,5))/4
def best(rows):
    s={P:meandiff(rows,P) for P in range(1,15)}
    return min(s,key=s.get), s
