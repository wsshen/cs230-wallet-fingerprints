#!/usr/bin/env python3
"""Preliminary experiments: does wallet skill persist, and does it add to the price?

    python3 prelim.py            # reads ./data, writes results.md

Needs pandas + numpy only. All splits are by time; wallet skill at evaluation time
uses only markets that had already resolved.
"""
import glob, json, os, sys
import numpy as np, pandas as pd

D = sys.argv[1] if len(sys.argv) > 1 else "data"
K_SHRINK, MIN_TR, RNG = 20, 10, np.random.default_rng(230)
out = []


def say(s=""):
    print(s); out.append(s)


def load():
    mk = pd.DataFrame([json.loads(l) for l in open(os.path.join(D, "markets.jsonl"))])
    mk = mk.drop_duplicates("condition_id").set_index("condition_id")
    fr = []
    for f in glob.glob(os.path.join(D, "trades", "*.csv.gz")):
        cid = os.path.basename(f)[:-7]
        if cid not in mk.index:
            continue
        try:
            t = pd.read_csv(f, usecols=["wallet", "side", "outcome_index", "price", "size", "ts"])
        except Exception:
            continue
        if len(t):
            t["cid"] = cid
            fr.append(t)
    t = pd.concat(fr, ignore_index=True)
    del fr
    t["wallet"] = t.wallet.astype("category")
    t = t[t.outcome_index.isin([0, 1]) & t.side.isin(["BUY", "SELL"])]
    t = t[(t.price > 0) & (t.price < 1) & (t["size"] > 0)].copy()
    t["p0"] = np.where(t.outcome_index == 0, t.price, 1 - t.price)      # price of outcome 0
    t["dir"] = np.where((t.side == "BUY") == (t.outcome_index == 0), 1, -1)  # +1 = bets on outcome 0
    t["y"] = (mk.winner_index.reindex(t.cid).values == 0).astype(int)
    t["edge"] = t["dir"] * (t.y - t.p0)             # profit per share if held to resolution
    t["notional"] = t["size"] * t.price
    t["ok"] = t.p0.between(0.05, 0.95)           # drop near-certain prices (post-outcome cleanup trades)
    g = t.groupby("cid").ts
    mk["t_first"], mk["t_last"], mk["n_trades"] = g.min(), g.max(), g.size()
    ct = pd.to_datetime(mk.closed_time, errors="coerce", utc=True, format="mixed")
    mk["resolved"] = np.fmax(mk.t_last, ct.astype("int64") // 10**9 * ct.notna())
    mk = mk[mk.n_trades.fillna(0) >= 30]
    return mk, t[t.cid.isin(mk.index)]


def skill_table(t, mk, cutoff):
    """Shrunk mean edge per wallet from markets fully resolved by `cutoff`."""
    past = t[t["ok"] & t.cid.isin(mk.index[mk.resolved <= cutoff])]
    g = past.groupby("wallet").edge.agg(["sum", "size", "mean"])
    g["skill"] = g["sum"] / (g["size"] + K_SHRINK)
    return g


def sp(a, b):
    return a.rank().corr(b.rank())   # Spearman without scipy


def cluster_t(x, groups):
    """t-stat of mean(x) with standard errors clustered by market."""
    s = pd.DataFrame({"x": x.values, "g": groups.values}).groupby("g").x.agg(["sum", "size"])
    m = s["sum"].sum() / s["size"].sum()
    resid = s["sum"] - m * s["size"]
    se = np.sqrt((resid ** 2).sum()) / s["size"].sum()
    return m, (m / se if se > 0 else np.nan)


def logit(p):
    p = np.clip(p, 0.01, 0.99)
    return np.log(p / (1 - p))


def fit_logistic(X, y, ridge=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def snapshots(t, mk, cids, skill):
    """One row per market at the midpoint of its trading life: price + order-flow signals."""
    rows = []
    sk = skill.skill
    for cid, g in t[t.cid.isin(cids)].groupby("cid"):
        m = mk.loc[cid]
        cut = m.t_first + 0.5 * (m.t_last - m.t_first)
        pre = g[g.ts <= cut].sort_values("ts")
        if len(pre) < 20:
            continue
        last = pre.tail(20)
        p = float((last.p0 * last["size"]).sum() / last["size"].sum())
        if not 0.05 <= p <= 0.95:
            continue
        s = sk.reindex(pre.wallet).fillna(0).values
        tot = pre.notional.sum()
        rows.append({"cid": cid, "p": p, "y": int(m.winner_index == 0),
                     "flow": (pre["dir"] * pre.notional).sum() / tot,
                     "smart": (pre["dir"] * pre.notional * s).sum() / tot,
                     "known": (pre.notional * (s != 0)).sum() / tot})
    return pd.DataFrame(rows)


def main():
    mk, t = load()
    say("# Preliminary results: wallet skill on Polymarket\n")
    say("## Data")
    say("- Markets: %d, trades: %d, wallets: %d" % (len(mk), len(t), t.wallet.nunique()))
    say("- Trades at prices 0.05-0.95 (used for skill): %d" % t["ok"].sum())
    say("- Date range: %s to %s" % (pd.to_datetime(t.ts.min(), unit="s").date(),
                                    pd.to_datetime(t.ts.max(), unit="s").date()))
    wc = t.groupby("wallet").size()
    say("- Trades per wallet: median %d, 90th pct %d; top 1%% of wallets make %.0f%% of trades"
        % (wc.median(), wc.quantile(.9), 100 * wc[wc >= wc.quantile(.99)].sum() / wc.sum()))
    m_all, t_all = cluster_t(t[t["ok"]].edge, t[t["ok"]].cid)
    say("- Average taker edge per share: %+.4f (t=%.1f, clustered by market)\n" % (m_all, t_all))

    T1, T2 = mk.resolved.quantile(.6), mk.resolved.quantile(.8)
    val_ids = mk.index[(mk.t_first > T1) & (mk.resolved <= T2)]
    test_ids = mk.index[mk.t_first > T2]
    say("## Time split")
    say("- Skill fitted on markets resolved before %s; test markets opened after %s"
        % (pd.to_datetime(T1, unit="s").date(), pd.to_datetime(T2, unit="s").date()))
    say("- Validation markets: %d, test markets: %d\n" % (len(val_ids), len(test_ids)))
    skA, skB = skill_table(t, mk, T1), skill_table(t, mk, T2)

    # 1. persistence at wallet level
    tt = t[t["ok"] & t.cid.isin(test_ids)]
    fut = tt.groupby("wallet").edge.agg(["mean", "size"])
    j = skB.join(fut, how="inner", rsuffix="_test")
    j = j[(j["size"] >= MIN_TR) & (j["size_test"] >= MIN_TR)]
    say("## 1. Does skill persist?")
    if len(j) >= 50:
        rho = sp(j.skill, j.mean_test)
        boots = []
        for _ in range(500):
            b = j.sample(len(j), replace=True, random_state=int(RNG.integers(1 << 31)))
            boots.append(sp(b.skill, b.mean_test))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        say("- Wallets with >=%d trades before and after: %d" % (MIN_TR, len(j)))
        say("- Spearman correlation, past skill vs future edge: %.3f (95%% CI %.3f to %.3f)" % (rho, lo, hi))
        rho_raw = sp(j["mean"], j.mean_test)
        say("- Same with the unshrunk past mean: %.3f\n" % rho_raw)
        j["q"] = pd.qcut(j.skill.rank(method="first"), 5, labels=["Q1 (worst)", "Q2", "Q3", "Q4", "Q5 (best)"])
        say("| Past-skill quintile | Wallets | Past skill | Future edge per share |")
        say("|---|---|---|---|")
        for q, g in j.groupby("q", observed=True):
            say("| %s | %d | %+.4f | %+.4f |" % (q, len(g), g.skill.mean(), g.mean_test.mean()))
    else:
        say("- Too few repeat wallets (%d) for this test." % len(j))
    say()

    # 2. trade level, clustered by market
    say("## 2. Do trades by skilled wallets do better? (test markets, each trade one observation)")
    tt = tt.assign(skill=skB.skill.reindex(tt.wallet).values, n_past=skB["size"].reindex(tt.wallet).values)
    kn = tt[tt.n_past >= MIN_TR].copy()
    say("- Test trades: %d; from wallets with a track record: %d (%.0f%%)\n"
        % (len(tt), len(kn), 100 * len(kn) / max(len(tt), 1)))
    if len(kn) >= 500:
        kn["q"] = pd.qcut(kn.skill.rank(method="first"), 5, labels=["Q1 (worst)", "Q2", "Q3", "Q4", "Q5 (best)"])
        say("| Wallet group | Trades | Mean edge | t-stat |")
        say("|---|---|---|---|")
        for q, g in kn.groupby("q", observed=True):
            m, ts = cluster_t(g.edge, g.cid)
            say("| %s | %d | %+.4f | %.1f |" % (q, len(g), m, ts))
        new = tt[~(tt.n_past >= MIN_TR)]
        m, ts = cluster_t(new.edge, new.cid)
        say("| No track record | %d | %+.4f | %.1f |" % (len(new), m, ts))
        top, bot = kn[kn.q == "Q5 (best)"], kn[kn.q == "Q1 (worst)"]
        d = pd.concat([top.assign(e=top.edge), bot.assign(e=-bot.edge)])
        m, ts = cluster_t(d.e, d.cid)
        say("\n- Following the best quintile and fading the worst: %+.4f per share (t=%.1f)" % (m, ts))
    say()

    # 3. market level: does the skill-weighted flow improve on the price?
    say("## 3. Does skill-weighted order flow beat the price? (one forecast per market, at mid-life)")
    va, te = snapshots(t, mk, val_ids, skA), snapshots(t, mk, test_ids, skB)
    say("- Validation markets with a usable snapshot: %d, test: %d" % (len(va), len(te)))
    if len(va) >= 40 and len(te) >= 40:
        def X(d, cols, ref):
            z = [(d[c] - ref[c].mean()) / (ref[c].std() + 1e-12) for c in cols]
            return np.column_stack([np.ones(len(d)), logit(d.p.values)] + z)
        preds = {"Market price": te.p.values}
        for name, cols in [("Recalibrated price", []), ("Price + raw flow", ["flow"]),
                           ("Price + skill-weighted flow", ["smart"])]:
            w = fit_logistic(X(va, cols, va), va.y.values.astype(float))
            preds[name] = 1 / (1 + np.exp(-X(te, cols, va) @ w))
        y = te.y.values
        base = (preds["Market price"] - y) ** 2
        say("\n| Forecast | Brier | Log loss | Brier change vs price (95% CI) |")
        say("|---|---|---|---|")
        for name, p in preds.items():
            p = np.clip(p, 1e-4, 1 - 1e-4)
            br = (p - y) ** 2
            ll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            if name == "Market price":
                ci = "baseline"
            else:
                d = br - base
                bs = [d[RNG.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                ci = "%+.4f (%+.4f to %+.4f)" % (d.mean(), *np.percentile(bs, [2.5, 97.5]))
            say("| %s | %.4f | %.4f | %s |" % (name, br.mean(), ll, ci))
        say("\n- Share of pre-snapshot volume from wallets with any history: %.0f%%" % (100 * te.known.mean()))
        say("- Negative Brier change means better than the price.")
    else:
        say("- Too few markets for this test; collect more.")
    open("results.md", "w").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
