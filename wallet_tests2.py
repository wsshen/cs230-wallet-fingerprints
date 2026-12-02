#!/usr/bin/env python3
"""Two more tests of the wallet embedding (appends to results.md):

  9.  Synthetic split wallets: cut one wallet's orders into two fake wallets and check whether
      the linking method pairs them up again, and how often it pairs wallets that were not split.
  12. Downstream use: predict a wallet's later results from an embedding of its earlier orders.

    python3 wallet_tests2.py
Uses the pooled encoder that never trained on the 936 held-out wallets; only those are split.
"""
import numpy as np, pandas as pd, torch
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import wallet_types as WT
from wallet_dig import embed
from wallet_tests import Hand, win, load

out = []
KEYS = ["w", "ts", "cid", "edge", "mo", "c", "lsize", "dir", "buy", "res"]


def say(s=""):
    print(s); out.append(s)


def grid_all(H, wallets, k=16):
    lo, hi = H.start[wallets], H.start[wallets] + H.n[wallets] - WT.W
    return lo[:, None] + (np.linspace(0, 1, k)[None, :] * (hi - lo)[:, None]).astype(int)


def split_test(base, H0, net, mode, rng, free=False, bs=4096):
    un = WT.unseen_wallets(H0)
    cand = un[H0.n[un] >= 800]
    chosen = np.sort(rng.choice(cand, min(400, len(cand)), replace=False))
    w = base["w"].astype("int64").copy()
    nw = int(w.max()) + 1
    for k, a in enumerate(chosen):
        s, e = H0.start[a], H0.start[a] + H0.n[a]
        if mode == "order":                      # every order goes to one of two wallets at random
            m = rng.random(e - s) < 0.5
        else:                                    # every market is handled by one of the two wallets
            cid = base["cid"][s:e]
            u = np.unique(cid)
            m = np.isin(cid, u[rng.random(len(u)) < 0.5])
        w[s:e][m] = nw + k
    o = np.lexsort((base["ts"], w))
    d = {}
    for key in KEYS:
        d[key] = base[key][o]
        if free:                                 # caller no longer needs base: release memory as we go
            del base[key]
    d["w"] = w[o].astype("int32")
    H = WT.Hist(d=d)
    twin = {int(a): nw + k for k, a in enumerate(chosen)}
    ent = np.flatnonzero(H.n >= WT.MIN_ORDERS)
    pos = {int(e): i for i, e in enumerate(ent)}
    pairs = [(pos[a], pos[b]) for a, b in twin.items() if a in pos and b in pos]
    res = {}
    g = grid_all(H, ent)
    hand = Hand(H, g[:, ::4])
    hf = hand.hist(win(H, g)).mean(1)
    hf = (hf - hf.mean(0)) / (hf.std(0) + 1e-6)
    for name, z in [("Learned embedding", embed(net, H, g, bs=bs)), ("Histogram descriptor", hf / np.linalg.norm(hf, axis=1, keepdims=True))]:
        S = z @ z.T
        np.fill_diagonal(S, -1)
        nn = S.argmax(1)
        mutual = nn[nn] == np.arange(len(ent))
        a, b = np.array(pairs).T
        hit = nn[a] == b                                        # a half whose nearest neighbour is its twin
        both = hit & (nn[b] == a)
        sim = S[np.arange(len(ent)), nn]
        truth = np.zeros(len(ent), bool); truth[a[both]] = True  # mutual pairs that are real twins (indexed by a)
        cand_i = np.flatnonzero(mutual & (np.arange(len(ent)) < nn))
        is_true = np.array([(i in set(a[both])) or (nn[i] in set(a[both])) for i in cand_i])
        rows = []
        for tau in [0.0, 0.8, 0.9, 0.95]:
            f = sim[cand_i] >= tau
            rows.append((tau, f.sum(), (f & is_true).sum()))
        res[name] = (hit.mean(), both.mean(), rows, len(pairs), len(ent))
    return res


def downstream(H, net, rng, z=None):
    ok = H.ok
    z = embed(net, H, H.grid(ok, "train", 8)) if z is None else z
    hand = Hand(H, H.grid(ok, "train", 4))
    hf = hand.hist(win(H, H.grid(ok, "train", 8))).mean(1)
    usd = np.expm1(H.lsize)
    rows = []
    for a in ok:
        s, m, e = H.start[a], H.split[a], H.start[a] + H.n[a]
        r = {}
        for tag, (i, j) in [("early", (s, m)), ("late", (m, e))]:
            ed = H.edge[i:j]; k = ~np.isnan(ed)
            sh = usd[i:j] / H.c[i:j]
            r[tag + "_edge"] = ed[k].mean() if k.sum() >= 20 else np.nan
            r[tag + "_roi"] = (sh[k] * ed[k]).sum() / max(usd[i:j][k].sum(), 1) if k.sum() >= 20 else np.nan
            r[tag + "_logvol"] = np.log1p(usd[i:j].sum())
            r[tag + "_pace"] = np.log((j - i) / ((H.ts[j - 1] - H.ts[i]) / 86400 + 1))
            mo = H.mo[i:j]; km = ~np.isnan(mo)
            r[tag + "_mo"] = mo[km].mean() if km.sum() >= 20 else np.nan
        rows.append(r)
    p = pd.DataFrame(rows)
    feats = {"Past value of the same quantity": None, "Histogram descriptor (86 numbers)": hf, "Learned embedding (32 numbers)": z,
             "Embedding + past value": "both"}
    targets = [("late_edge", "early_edge", "Profit per share, later period"), ("late_roi", "early_roi", "Return on money staked, later period"),
               ("late_mo", "early_mo", "5-minute markout, later period"), ("late_logvol", "early_logvol", "Volume traded, later period"),
               ("late_pace", "early_pace", "Orders per day, later period")]
    say("\n## Test 12: does the embedding predict a wallet's later results?")
    say("Inputs come from each wallet's first 70%% of orders, targets from its last 30%%. Rank correlation between prediction and outcome, 5-fold cross-validation over %d wallets (ridge regression).\n" % len(ok))
    say("| Target | Wallets | " + " | ".join(feats) + " |\n|---|---|" + "---|" * len(feats))
    kf = KFold(5, shuffle=True, random_state=0)
    for t, past, name in targets:
        k = (p[t].notna() & p[past].notna()).values
        y = p[t].values[k]
        y = np.clip(y, *np.quantile(y, [0.01, 0.99]))
        cells = []
        for fname, X in feats.items():
            pv = np.clip(p[past].values[k], *np.quantile(p[past].values[k], [0.01, 0.99]))[:, None]
            X = pv if X is None else (np.column_stack([z[k], pv]) if isinstance(X, str) else X[k])
            pred = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))), X, y, cv=kf)
            cells.append("%.3f" % pd.Series(pred).corr(pd.Series(y), method="spearman") if False else "%.3f" % (pd.Series(pred).rank().corr(pd.Series(y).rank())))
        say("| %s | %d | " % (name, k.sum()) + " | ".join(cells) + " |")
    # classification: profitable in the later period?
    k = (p.late_roi.notna() & p.early_roi.notna()).values
    yb = (p.late_roi.values[k] > 0).astype(int)
    say("\nWill the wallet be profitable in the later period? (%d wallets, %.0f%% are). Area under the ROC curve, 0.5 = guessing:\n" % (k.sum(), 100 * yb.mean()))
    for fname, X in feats.items():
        pv = np.clip(p.early_roi.values[k], -1, 1)[:, None]
        X = pv if X is None else (np.column_stack([z[k], pv]) if isinstance(X, str) else X[k])
        pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=6, max_iter=500)), X, yb, cv=kf, method="predict_proba")[:, 1]
        say("- %s: %.3f" % (fname, roc_auc_score(yb, pr)))


def main():
    rng = np.random.default_rng(0)
    raw = np.load("hist_cache.npz")
    base = {k: raw[k] for k in KEYS}
    H0 = WT.Hist(d=base)
    net = load("pool", "ckpt3/encoder_pool_unseen.pt")
    say("\n# More tests of the wallet embedding")
    say("\n## Test 9: can the method re-link a wallet that was split in two?")
    say("Wallets the encoder never trained on are cut into two fake wallets, then hidden among all the others.\n")
    say("| How the wallet was split | Method | Split wallets | Wallets searched | A half's nearest neighbour is its twin | Both halves pick each other |\n|---|---|---|---|---|---|")
    detail = []
    for mode, label in [("order", "Each order assigned at random"), ("market", "Each market assigned to one half")]:
        r = split_test(base, H0, net, mode, rng)
        for name, (hit, both, rows, npair, nent) in r.items():
            say("| %s | %s | %d | %d | %.1f%% | %.1f%% |" % (label, name, npair, nent, 100 * hit, 100 * both))
            detail.append((label, name, rows, npair))
    say("\nMutual-nearest-neighbour pairs flagged at each similarity threshold, and how many are real split pairs:\n")
    say("| Split | Method | Threshold | Pairs flagged | Real split pairs among them | Share of split wallets recovered |\n|---|---|---|---|---|---|")
    for label, name, rows, npair in detail:
        for tau, nf, nt in rows:
            say("| %s | %s | %.2f | %d | %d | %.0f%% |" % (label, name, tau, nf, nt, 100 * nt / npair))
    downstream(H0, load("pool", "ckpt3/encoder_pool.pt"), rng)
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
