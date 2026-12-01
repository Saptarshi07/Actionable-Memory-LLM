Revision analyses. Set ROOT in core.py to the "final submission" data folder.
Run: python3 bic.py; python3 mixed.py; python3 mixed_all.py; python3 stat.py; python3 tables.py
Encoding (verified by reproducing every best-partition claim in the paper):
history pairs = (self, co-player), oldest round first, 'L' = cooperate in all files
(interchange-LR files are stored in canonical labels).
bic.py       -> Supp. Table 22 (BIC, AIC, history-level cross-validation)
mixed*.py    -> Supp. Table 23 (lag-wise mutual information, mixed-lag and counting partitions)
stat.py      -> Supp. Table 24 (self-play stationary distributions, eps = 0.001/0.01/0.05)
tables.py    -> supp_tables.tex
