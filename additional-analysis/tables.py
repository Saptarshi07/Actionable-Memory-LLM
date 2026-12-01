import json
from core import NAME, MODELS, TREAT
B=json.load(open('bic.json')); A=json.load(open('mixed_all.json')); S=json.load(open('stat.json')); M=json.load(open('mixed.json'))
short={1:'Trivial',2:'CC-iso',3:'Self-react.',4:'DD-iso',5:'DC-iso',6:'Reactive',7:'CD-iso',8:'Agree-dis.',9:'CC\\&CD-iso',10:'Counting',11:'CC\\&DC-iso',12:'P12',13:'P13',14:'P14',15:'Full $P_0$'}
L=[]
L.append(r"""% ---------- Supplementary Table S-A: penalized partition selection ----------
\begin{table}[h]\centering\small
\begin{tabular}{llllrrl}
\hline
Model & Treatment & BIC-best $P^4$ & CV-best $P^4$ & $\Delta$BIC(CC-iso) & rank of $P_0^4$ & BIC-best $(P,k)$\\
\hline""")
for mn_m,mn in MODELS:
  for t,tn in TREAT:
    out=B[f"{mn}|{tn}"]; r4=sorted([r for r in out if r['k']==4],key=lambda r:r['BIC'])
    cv=min([r for r in out if r['k']==4],key=lambda r:r['CV'])
    cc=next(r for r in r4 if r['P']==2); full=[r['P'] for r in r4].index(15)+1
    ob=min(out,key=lambda r:r['BIC'])
    L.append(f"{mn} & {tn} & {short[r4[0]['P']]} & {short[cv['P']]} & {cc['BIC']-r4[0]['BIC']:.1f} & {full}/15 & {short[ob['P']]}, $k={ob['k']}$\\\\")
L.append(r"""\hline\end{tabular}
\caption{\textbf{Penalized selection among product partitions.} BIC$(P^k)=2|D|\,\mathrm{CE}_{P^k}+m(P^k)\ln|D|$, with $m$ the number of non-empty blocks and $|D|=1536$. CV: 8-fold cross-validated log-loss with folds over histories (all six replies of a history held out together), add-$\tfrac12$ smoothing, averaged over 5 random fold assignments. $\Delta$BIC(CC-iso) is the BIC of the CC-isolating product $P_2^4$ minus that of the BIC-best $P^4$ (0 = CC-isolating is best). Rank of $P_0^4$: position of the full product partition among the 15 base partitions at $k=4$. Last column: BIC-best over all base partitions and $k\in\{1,\dots,4\}$.}
\end{table}
""")
L.append(r"""% ---------- Supplementary Table S-B: recency and non-product partitions ----------
\begin{table}[h]\centering\small
\begin{tabular}{llrrrrlrr}
\hline
 & & \multicolumn{4}{c}{$I(a;\,o_{t-i})$ (nats)} & BIC-best mixed & $\Delta$BIC vs & $\Delta$BIC best\\
Model & Treatment & $i{=}1$ & $i{=}2$ & $i{=}3$ & $i{=}4$ & lag $1/2/3/4$ & best product & counting\\
\hline""")
pure=['#CC in last 4',"#co-player C in last 4","#own C in last 4","co-player C − own C (cum. reciprocity)",'#C total (majority)','Rounds since last CC','Any non-CC in last 4 (trigger)']
sym={'F':'$P_0$','CC':'CC','-':'--'}
for mn_m,mn in MODELS:
  for t,tn in TREAT:
    k=f"{mn}|{tn}"; d=M[k]; mi=d['MI_full']
    mix=A[k][0]; lab='/'.join(sym.get(x,x) for x in mix[1].split('/'))
    bp=d['best_product'][0]; bc=min(d['feat'][f][0] for f in pure)
    L.append(f"{mn} & {tn} & {mi[0]:.3f} & {mi[1]:.3f} & {mi[2]:.3f} & {mi[3]:.3f} & {lab} & $-${bp-mix[0]:.1f} & $+${bc-bp:.1f}\\\\")
L.append(r"""\hline\end{tabular}
\caption{\textbf{Recency and non-product partitions.} $I(a;o_{t-i})$: mutual information between the reply and the outcome $i$ rounds back (full partition of that single round). Mixed partitions use a separate base partition (any of the 15 in Table 1) at each lag $i=1,\dots,4$ ($15^4=50{,}625$ partitions); numbers refer to Table 1, $P_0$ = full, CC = CC-isolating, -- = round ignored. $\Delta$BIC vs best product: improvement of the best mixed partition over the best product partition $P^k$ (Supplementary Table S-A). Last column: BIC of the best \emph{counting/threshold} partition (number of CC outcomes, of co-player C's, of own C's, co-player-minus-own C's, total C's, rounds since last CC, or any non-CC outcome, all over the last four rounds) minus BIC of the best product partition; positive values mean the counting partition is worse.}
\end{table}
""")
L.append(r"""% ---------- Supplementary Table S-C: self-play stationary distributions ----------
\begin{table}[h]\centering\small
\begin{tabular}{llrrrrrrrr}
\hline
 & & \multicolumn{4}{c}{$\varepsilon=0.01$} & \multicolumn{4}{c}{$\varepsilon=0.05$}\\
Model & Treatment & coop. & CC$^4$ & DD$^4$ & $n_{90}$ & coop. & CC$^4$ & DD$^4$ & $n_{90}$\\
\hline""")
for mn_m,mn in MODELS:
  for t,tn in TREAT:
    a=S[f"{mn}|{tn}"]['0.01']; b=S[f"{mn}|{tn}"]['0.05']
    L.append(f"{mn} & {tn} & {a['coop']:.2f} & {a['allCC']:.2f} & {a['allDD']:.2f} & {a['n90']} & {b['coop']:.2f} & {b['allCC']:.2f} & {b['allDD']:.2f} & {b['n90']}\\\\")
L.append(r"""\hline\end{tabular}
\caption{\textbf{Histories visited in self-play.} Each model plays against itself using its elicited memory-4 strategy $\sigma(h)$ (empirical frequency of C over the six replies), with each intended action flipped independently with probability $\varepsilon$; the resulting 256-state Markov chain is ergodic, so its stationary distribution does not depend on initial moves. coop.: long-run cooperation rate; CC$^4$, DD$^4$: stationary mass on the histories with four consecutive mutual cooperations or defections; $n_{90}$: smallest number of the 256 histories that carry 90\% of the stationary mass.}
\end{table}
""")
open('supp_tables.tex','w').write('\n'.join(L))
print('\n'.join(L))
