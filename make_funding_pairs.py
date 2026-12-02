#!/usr/bin/env python3
"""Pairs to check against on-chain funding: the candidate linked pairs from both encoders, plus two
control groups (nearest neighbours that missed the threshold, and random pairs). Writes funding_pairs.csv.

    python3 make_funding_pairs.py
"""
import numpy as np, pandas as pd

rng = np.random.default_rng(0)
rows = []
for f, group in [("linked_pairs.csv", "candidate (final encoder)"), ("linked_pairs_first_model.csv", "candidate (first encoder)")]:
    d = pd.read_csv(f)
    for r in d.itertuples():
        rows.append((group, r.wallet_a, r.wallet_b, bool(r.same_minute_share > 0.10 and r.market_jaccard > 0.10)))
# controls, from the final encoder's embeddings
addr = pd.read_csv("wallets.csv").wallet.values
n = np.bincount(np.load("hist_cache.npz")["w"], minlength=len(addr))
ok = np.flatnonzero(n >= 256)
e = np.load("ckpt3/final_emb.npz")
ztr, zte = e["g"], e["te"]
z = ztr + zte
z /= np.linalg.norm(z, axis=1, keepdims=True)
S = z @ z.T
np.fill_diagonal(S, -1)
nn = S.argmax(1)
cross = np.minimum((ztr * zte[nn]).sum(1), (zte * ztr[nn]).sum(1))
tau = np.median((ztr * zte).sum(1))
near = np.flatnonzero((nn[nn] == np.arange(len(ok))) & (np.arange(len(ok)) < nn) & (cross < tau))
for i in rng.choice(near, min(300, len(near)), replace=False):
    rows.append(("control: nearest neighbours below threshold", addr[ok[i]], addr[ok[nn[i]]], False))
k = 0
while k < 300:
    i, j = rng.integers(0, len(ok), 2)
    if i != j:
        rows.append(("control: random pairs", addr[ok[i]], addr[ok[j]], False)); k += 1
p = pd.DataFrame(rows, columns=["group", "wallet_a", "wallet_b", "strong"])
p.to_csv("funding_pairs.csv", index=False)
print(p.groupby("group").agg(pairs=("strong", "size"), strongly_confirmed=("strong", "sum")))
print("distinct wallets:", len(set(p.wallet_a) | set(p.wallet_b)))
