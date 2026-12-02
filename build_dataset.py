#!/usr/bin/env python3
"""Turn the raw trades into one flat table of orders for the neural network.

    python3 build_dataset.py data2        # writes nn_data.npz (needs pandas + numpy)

One row per order (a wallet's fills in the same second and direction, merged), at prices
0.05-0.95, sorted by wallet then time, so a wallet's history is the rows just above it.
Everything in `ctx` is known at the moment the order is placed.
"""
import warnings
import numpy as np, pandas as pd
import prelim as P
import prelim2 as P2

warnings.simplefilter("ignore", FutureWarning)
H = 300


def main():
    mk, t = P.load()
    t["px"] = t.p0 * t["dir"]
    t = (t.groupby(["cid", "wallet", "ts", "dir"], sort=False, observed=True)
          .agg(px=("px", "max"), size=("size", "sum")).reset_index())
    t["p0"] = t.px * t["dir"]
    t["cid"] = t.cid.astype("category")
    t = t.sort_values(["cid", "ts"], kind="stable").reset_index(drop=True)

    # market state just before each order
    n = len(t)
    gap, mom, act = np.zeros(n), np.zeros(n), np.zeros(n)
    wc, tsa, pa, da = t.wallet.cat.codes.values, t.ts.values, t.p0.values, t["dir"].values
    for cid, idx in t.groupby("cid", observed=True).indices.items():
        ts, p, w, d = tsa[idx], pa[idx], wc[idx], da[idx]
        m = len(idx); ar = np.arange(m)
        prev = np.maximum.accumulate(np.where(np.r_[True, w[1:] != w[:-1]], ar, 0)) - 1  # last order by another wallet
        ok = prev >= 0
        pp = p[np.clip(prev, 0, None)]
        gap[idx] = np.where(ok, d * (p - pp), 0)                 # how far this order moved the price
        k = np.searchsorted(ts, ts - H, side="right") - 1         # last order at least 5 minutes earlier
        mom[idx] = np.where(ok & (k >= 0), d * (pp - p[np.clip(k, 0, None)]), 0)   # prior 5-min move, in order direction
        act[idx] = ar - np.searchsorted(ts, ts - H, side="left")  # orders in the last 5 minutes
    t["mo300"], t["mo3600"] = P2.markout(t, 300), P2.markout(t, 3600)

    y = (mk.winner_index.reindex(t.cid).values == 0).astype(int)
    t["edge"] = da * (y - pa)
    t["res"] = mk.resolved.reindex(t.cid).values.astype("int64")
    end = pd.to_datetime(mk.end_date, errors="coerce", utc=True, format="mixed")
    end = (end.astype("int64") // 10**9).where(end.notna(), mk.t_last)
    c = np.where(da > 0, pa, 1 - pa)                              # price paid per share
    ctx = np.column_stack([
        c, np.log1p(t["size"].values * c), gap, mom, np.log1p(act),
        np.log1p(tsa - mk.t_first.reindex(t.cid).values),
        np.log1p(np.clip(end.reindex(t.cid).values - tsa, 0, None)),
        (mk.outcomes.map(lambda o: tuple(o) != ("Yes", "No")).reindex(t.cid).values).astype(float)]).astype("float32")
    t["ev"] = pd.factorize(mk.event_id.reindex(t.cid).values)[0]
    t["cidc"], t["wc"] = t.cid.cat.codes.values, wc

    keep = (t.p0.between(0.05, 0.95)).values
    t, ctx = t[keep].reset_index(drop=True), ctx[keep]
    o = np.lexsort((t.ts.values, t.wc.values))
    t, ctx = t.iloc[o].reset_index(drop=True), ctx[o]
    cats = t.wallet.cat.categories
    codes, uniq = pd.factorize(t.wc.values)
    t["wc"] = codes
    wallet_addr = np.array(cats[uniq], dtype=str)

    # causal wallet summary: mean 5-min markout of the wallet's orders placed > 5 minutes earlier
    key = t.wc.values.astype("int64") * 10**11 + t.ts.values
    mo = t.mo300.values
    cs = np.r_[0, np.cumsum(np.nan_to_num(mo))]
    cn = np.r_[0, np.cumsum(~np.isnan(mo))]
    start = np.searchsorted(key, t.wc.values.astype("int64") * 10**11, side="left")
    upto = np.maximum(np.searchsorted(key, key - H, side="left"), start)
    past_n = cn[upto] - cn[start]
    past_mean = (cs[upto] - cs[start]) / (past_n + 20)
    pos = np.arange(len(t)) - start                              # number of earlier orders by this wallet

    np.savez("nn_data.npz", ctx=ctx, mo300=t.mo300.values.astype("float32"),
             mo3600=t.mo3600.values.astype("float32"), edge=t.edge.values.astype("float32"),
             ts=t.ts.values.astype("int64"), res=t.res.values, wallet=t.wc.values.astype("int32"),
             cid=t.cidc.values.astype("int32"), ev=t.ev.values.astype("int32"),
             dir=da[keep][o].astype("int8"), pos=pos.astype("int32"),
             past_n=past_n.astype("float32"), past_mean=past_mean.astype("float32"),
             wallet_addr=wallet_addr, cid_names=np.array(t.cid.cat.categories, dtype=str),
             ctx_names=np.array(["price_paid", "log_size_usd", "price_gap", "momentum_5m", "log_activity_5m",
                                 "log_market_age", "log_time_to_end", "sports_like"]))
    print("orders %d, wallets %d, with 5-min label %d" % (len(t), t.wc.nunique(), (~np.isnan(mo)).sum()))
    print(pd.DataFrame(ctx, columns=["c", "lsize", "gap", "mom", "lact", "lage", "lend", "sports"]).describe().T[["mean", "std", "min", "max"]])
    print("past_n>=20 share of labelled orders: %.3f" % (past_n[~np.isnan(mo)] >= 20).mean())
    for nm, v in [("gap", gap[keep][o]), ("mom", mom[keep][o]), ("past_mean", past_mean)]:
        k = ~np.isnan(mo)
        print("corr(mo300, %s) = %.3f" % (nm, np.corrcoef(mo[k], v[k])[0, 1]))


if __name__ == "__main__":
    main()
