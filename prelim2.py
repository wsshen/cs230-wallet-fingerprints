#!/usr/bin/env python3
"""Follow-up tests with more statistical power than prelim.py.

Fills by one wallet in the same second and direction are merged into one order, priced at
its worst fill. Markout = move in the price, in the order's direction, up to the last trade
by a DIFFERENT wallet within the horizon (so a wallet's own later trades cannot create it).

  A. Reliability: is wallet skill a stable trait? (random halves of events, same period)
  B. Markout persistence: skill from the first 60% of the calendar window, tested on the rest
  C. The same for hold-to-resolution edge

    python3 prelim2.py data2          # appends to results.md
"""
import warnings
import numpy as np, pandas as pd
import prelim as P

warnings.simplefilter("ignore", FutureWarning)
K, MIN_TR = 20, 20
HS = [(300, "5-minute"), (3600, "1-hour")]
out = []
LAB = ["Q1 (worst)", "Q2", "Q3", "Q4", "Q5 (best)"]


def say(s=""):
    print(s); out.append(s)


def ct(x, g):
    k = x.notna().values
    m, t = P.cluster_t(x[k], g[k])
    return "%+.4f (t=%.1f)" % (m, t)


def markout(t, H):
    fut = np.full(len(t), np.nan)
    wc, tsa, pa = t.wallet.cat.codes.values, t.ts.values, t.p0.values
    for cid, idx in t.groupby("cid", observed=True).indices.items():
        ts, p, w = tsa[idx], pa[idx], wc[idx]
        n = len(idx); ar = np.arange(n)
        start = np.maximum.accumulate(np.where(np.r_[True, w[1:] != w[:-1]], ar, 0))
        j = np.searchsorted(ts, ts + H, side="right") - 1
        j = np.where(w[j] == w, start[j] - 1, j)          # step back to another wallet's trade
        fut[idx] = np.where(j > ar, p[np.clip(j, 0, None)], np.nan)
    return t["dir"].values * (fut - pa)


def skill(tr, col):
    g = tr.groupby("wallet", observed=True)[col].agg(["sum", "count"])
    return g["sum"] / (g["count"] + K), g["count"]


def quint(df, target, cl, label):
    df = df[df[target].notna()]
    df = df.assign(q=pd.qcut(df.skill.rank(method="first"), 5, labels=LAB))
    say("| Past-skill quintile | Orders | Wallets | Future %s |" % label)
    say("|---|---|---|---|")
    for q, g in df.groupby("q", observed=True):
        say("| %s | %d | %d | %s |" % (q, len(g), g.wallet.nunique(), ct(g[target], g[cl])))
    top, bot = df[df.q == LAB[4]], df[df.q == LAB[0]]
    d = pd.concat([top.assign(e=top[target]), bot.assign(e=-bot[target])])
    say("\n- Best minus worst quintile: %s per share\n" % ct(d.e, d[cl]))


def main():
    mk, t = P.load()
    n_fill = len(t)
    t["px"] = t.p0 * t["dir"]
    t = (t.groupby(["cid", "wallet", "ts", "dir"], sort=False, observed=True)
          .agg(px=("px", "max"), size=("size", "sum")).reset_index())
    t["p0"] = t.px * t["dir"]
    t["cid"] = t.cid.astype("category")
    t = t.sort_values(["cid", "ts"], kind="stable").reset_index(drop=True)
    t["y"] = (mk.winner_index.reindex(t.cid).values == 0).astype(int)
    t["edge"] = t["dir"] * (t.y - t.p0)
    oc = mk.outcomes.map(tuple)
    mk["kind"] = np.where(oc == ("Up", "Down"), "crypto up/down", np.where(oc == ("Yes", "No"), "yes/no", "sports-like"))
    t["kind"] = mk.kind.reindex(t.cid).values
    t["ev"] = mk.event_id.reindex(t.cid).values
    for H, _ in HS:
        t["mo%d" % H] = markout(t, H)
    res, first = mk.resolved.reindex(t.cid).values, mk.t_first.reindex(t.cid).values
    keep = t.p0.between(0.05, 0.95).values
    t, res, first = t[keep], res[keep], first[keep]

    say("\n# Follow-up tests (more power)\n")
    say("- %d fills merged into %d orders; %d at prices 0.05-0.95 are used below" % (n_fill, len(keep), len(t)))
    wc = t.groupby("wallet", observed=True).size()
    say("- Wallets: %d; with >=20 orders: %d; with >=100: %d\n" % (len(wc), (wc >= 20).sum(), (wc >= 100).sum()))
    say("## Sample by market type")
    say("| Type | Markets | Orders | Taker edge to resolution | 5-minute markout | 1-hour markout |")
    say("|---|---|---|---|---|---|")
    for k, g in t.groupby("kind"):
        say("| %s | %d | %d | %s | %s | %s |" % (k, g.cid.nunique(), len(g), ct(g.edge, g.ev), ct(g.mo300, g.ev), ct(g.mo3600, g.ev)))
    say()

    say("## A. Is skill a stable wallet trait? (random halves of events, same period)")
    rng = np.random.default_rng(230)
    evs = pd.unique(t.ev)
    half = pd.Series(rng.integers(0, 2, len(evs)), index=evs).reindex(t.ev).values
    say("| Measure | Wallets (>=%d orders per half) | Spearman between halves |" % MIN_TR)
    say("|---|---|---|")
    for col, name in [("edge", "Edge to resolution")] + [("mo%d" % H, n + " markout") for H, n in HS]:
        a = t[half == 0].groupby("wallet", observed=True)[col].agg(["mean", "count"])
        b = t[half == 1].groupby("wallet", observed=True)[col].agg(["mean", "count"])
        j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
        j = j[(j.count_a >= MIN_TR) & (j.count_b >= MIN_TR)]
        bs = []
        for i in range(300):
            s = j.sample(len(j), replace=True, random_state=i)
            bs.append(P.sp(s.mean_a, s.mean_b))
        say("| %s | %d | %.3f (95%% CI %.3f to %.3f) |" % (name, len(j), P.sp(j.mean_a, j.mean_b), *np.percentile(bs, [2.5, 97.5])))
    say()

    T = t.ts.min() + 0.6 * (t.ts.max() - t.ts.min())
    Td = pd.to_datetime(T, unit="s").date()
    for H, name in HS:
        col = "mo%d" % H
        say("## B. Does %s markout persist? (skill from orders before %s, tested after)" % (name, Td))
        sk, n = skill(t[t.ts + H < T], col)
        te = t[t.ts >= T]
        te = te.assign(skill=sk.reindex(te.wallet).values, n_past=n.reindex(te.wallet).values)
        kn = te[te.n_past >= MIN_TR]
        say("- Test orders from wallets with >=%d earlier orders: %d of %d\n" % (MIN_TR, len(kn), len(te)))
        quint(kn, col, "ev", name + " markout")
        w = kn.groupby("wallet", observed=True).agg(skill=("skill", "first"), mo=(col, "mean"), n=(col, "count"))
        w = w[w.n >= MIN_TR]
        say("- Wallet-level Spearman, past vs future markout: %.3f (%d wallets)" % (P.sp(w.skill, w.mo), len(w)))
        say("- Edge to resolution for the same quintiles, test markets opened after the cutoff only:\n")
        quint(kn[first[(t.ts >= T).values][(te.n_past >= MIN_TR).values] > T], "edge", "ev", "edge to resolution")
        if H == 300:
            say("Best minus worst quintile by market type (%s markout):\n" % name)
            for k, gk in kn[kn[col].notna()].groupby("kind"):
                if gk.wallet.nunique() < 50:
                    continue
                gk = gk.assign(q=pd.qcut(gk.skill.rank(method="first"), 5, labels=False))
                d = pd.concat([gk[gk.q == 4].assign(e=lambda x: x[col]), gk[gk.q == 0].assign(e=lambda x: -x[col])])
                say("- %s: %s, %d orders" % (k, ct(d.e, d.ev), len(d)))
            say()

    say("## C. Does edge to resolution persist? (skill from markets resolved before %s, tested on markets opened after)" % Td)
    sk, n = skill(t[res <= T], "edge")
    te = t[first > T]
    te = te.assign(skill=sk.reindex(te.wallet).values, n_past=n.reindex(te.wallet).values)
    kn = te[te.n_past >= MIN_TR]
    say("- Test markets: %d; test orders from wallets with a track record: %d of %d\n" % (te.cid.nunique(), len(kn), len(te)))
    quint(kn, "edge", "ev", "edge to resolution")
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
