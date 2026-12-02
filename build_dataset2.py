#!/usr/bin/env python3
"""Attach each wallet's full trading history (all Polymarket markets) to the order table.

    python3 build_dataset2.py        # needs nn_data.npz, wallets.csv and data3/; writes nn_data2.npz

Rows kept: labelled orders in the sampled markets, by one of the pulled wallets, that have at
least 32 earlier orders in the wallet's history. History = the wallet's orders strictly earlier
in time; an old order's result is used only if it was already known (market resolved, or
5 minutes passed for the markout).
"""
import json, os, sys, time
import numpy as np, pandas as pd

L, K, H = 32, 200, 300
T0 = 1600000000


def cid_map(d):
    cmap = {c: i for i, c in enumerate(open("data3/markets_tried.txt").read().split())}
    for c in d["cid_names"]:
        cmap.setdefault(str(c), len(cmap))
    return cmap


def step1a(budget, only=None):
    """Read the wallet files in blocks of 500 -> hist_parts/part_N.npz. Returns True when all are done."""
    t0 = time.time()
    wl = pd.read_csv("wallets.csv").wallet.tolist()
    os.makedirs("hist_parts", exist_ok=True)
    cmap = None
    for p in range(0, len(wl), 500):
        path = "hist_parts/part_%d.npz" % p
        if os.path.exists(path) or (only is not None and p != only):
            continue
        if time.time() - t0 > budget:
            return False
        if cmap is None:
            cmap = cid_map(np.load("nn_data.npz"))
        cols = {k: [] for k in ["w", "cid", "ts", "p0", "dir", "size", "buy"]}
        for wi in range(p, min(p + 500, len(wl))):
            try:
                t = pd.read_csv("data3/wallets/%s.csv.gz" % wl[wi])
            except Exception:
                continue
            t = t[t.outcome_index.isin([0, 1]) & t.side.isin(["BUY", "SELL"]) & (t.price > 0) & (t.price < 1) & (t["size"] > 0)]
            buy = (t.side == "BUY").values
            cols["w"].append(np.full(len(t), wi, "int32"))
            cols["cid"].append(t.cid.map(cmap).values.astype("int32"))
            cols["ts"].append(t.ts.values.astype("int64"))
            cols["p0"].append(np.where(t.outcome_index == 0, t.price, 1 - t.price).astype("float32"))
            cols["dir"].append(np.where(buy == (t.outcome_index.values == 0), 1, -1).astype("int8"))
            cols["size"].append(t["size"].values.astype("float32"))
            cols["buy"].append(buy.astype("float32"))
        np.savez(path + ".tmp.npz", **{k: np.concatenate(v) for k, v in cols.items()})
        os.replace(path + ".tmp.npz", path)
        print("  read wallets %d-%d (%.0fs)" % (p, p + 499, time.time() - t0), flush=True)
    return True


def step1b():
    """Merge fills into orders, add the sample orders and market outcomes -> hist_cache.npz."""
    t0 = time.time()
    wl = pd.read_csv("wallets.csv").wallet.tolist()
    d = np.load("nn_data.npz")
    cmap = cid_map(d)
    parts = [np.load("hist_parts/part_%d.npz" % p) for p in range(0, len(wl), 500)]
    # the same wallets' orders in the market sample (these carry the 5-minute markout)
    wi = pd.Series(np.arange(len(wl)), index=wl).reindex(d["wallet_addr"]).values[d["wallet"]]
    k = ~np.isnan(wi)
    c, dr = d["ctx"][k, 0], d["dir"][k].astype("int8")
    cat = lambda name, extra: np.concatenate([p[name] for p in parts] + [extra])
    n3 = sum(len(p["w"]) for p in parts)
    w = cat("w", wi[k].astype("int32"))
    cid = cat("cid", np.array([cmap[str(x)] for x in d["cid_names"]], dtype="int32")[d["cid"][k]])
    ts = cat("ts", d["ts"][k])
    p0 = cat("p0", np.where(dr > 0, c, 1 - c).astype("float32"))
    dirs = cat("dir", dr)
    size = cat("size", (np.expm1(d["ctx"][k, 1]) / c).astype("float32"))
    buy = cat("buy", np.full(k.sum(), 0.5, "float32"))
    mo = np.r_[np.full(n3, np.nan, "float32"), d["mo300"][k]]
    samp = np.r_[np.zeros(n3, bool), np.ones(k.sum(), bool)]
    del parts
    # one order = same wallet, market, second and direction
    key = (w.astype("int64") << 49) | (cid.astype("int64") << 29) | ((ts - T0) << 1) | (dirs > 0)
    o = np.argsort(key, kind="stable")
    key = key[o]
    st = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    red = lambda f, x: f.reduceat(x[o], st)
    s3, ss = red(np.add, np.where(samp, 0, size)), red(np.add, np.where(samp, size, 0))
    n3r = red(np.add, (~samp).astype("float32"))
    h = pd.DataFrame({"w": w[o][st], "cid": cid[o][st], "ts": ts[o][st], "dir": dirs[o][st],
                      "p0": red(np.maximum, p0 * dirs) * dirs[o][st],          # worst fill price
                      "size": np.where(s3 > 0, s3, ss),
                      "buy": np.where(n3r > 0, red(np.add, np.where(samp, 0, buy)) / np.maximum(n3r, 1), 0.5),
                      "mo": red(np.fmax, mo)})
    del w, cid, ts, p0, dirs, size, buy, mo, samp, key, o
    meta = pd.DataFrame([json.loads(l) for l in open("data3/markets_meta.jsonl")])
    meta["code"] = meta.condition_id.map(cmap)
    meta = meta.dropna(subset=["code"]).drop_duplicates("code").set_index("code")
    res = pd.to_datetime(meta.closed_time.str[:19].str.replace("T", " "), errors="coerce", format="%Y-%m-%d %H:%M:%S")
    res = (res.astype("int64") // 10**9).where(res.notna(), 2**31 - 1)
    win = pd.to_numeric(meta.winner_index, errors="coerce").reindex(h.cid).values
    h["edge"] = np.where(np.isnan(win), np.nan, h["dir"] * ((win == 0) - h.p0)).astype("float32")
    h["res"] = np.where(np.isnan(h.edge), 2**31 - 1, res.reindex(h.cid).fillna(2**31 - 1).values).astype("int64")
    c = np.where(h["dir"] > 0, h.p0, 1 - h.p0)
    o = np.lexsort((h.ts.values, h.w.values))
    np.savez("hist_cache.npz", w=h.w.values[o].astype("int32"), cid=h.cid.values[o].astype("int32"),
             ts=h.ts.values[o].astype("int64"), dir=h["dir"].values[o].astype("int8"), c=c[o].astype("float32"),
             lsize=np.log1p(h["size"].values * c)[o].astype("float32"), buy=h.buy.values[o].astype("float32"),
             mo=h.mo.values[o].astype("float32"), edge=h.edge.values[o].astype("float32"), res=h.res.values[o].astype("int32"))
    print("step 1: %d history orders for %d wallets (%d fills pulled, %d sample orders), %.0f%% with a known outcome, %.0fs"
          % (len(h), len(wl), n3, k.sum(), 100 * h.edge.notna().mean(), time.time() - t0))


def step2():
    t0 = time.time()
    hc, d = np.load("hist_cache.npz"), np.load("nn_data.npz")
    hw, hts, hcid, hdir = hc["w"], hc["ts"], hc["cid"], hc["dir"].astype("float32")
    hcx, hls, hbuy, hmo, hedge, hres = hc["c"], hc["lsize"], hc["buy"], hc["mo"], hc["edge"], hc["res"].astype("int64")
    wl = pd.read_csv("wallets.csv").wallet.tolist()
    cmap = cid_map(d)
    lab = ~np.isnan(d["mo300"])
    T1, T2 = np.quantile(d["ts"][lab], [0.60, 0.75]).astype("int64")      # same split dates as train.py
    wi = pd.Series(np.arange(len(wl)), index=wl).reindex(d["wallet_addr"]).values[d["wallet"]]
    rows = np.flatnonzero(lab & ~np.isnan(wi))
    w, ts = wi[rows].astype("int64"), d["ts"][rows]
    hkey = hw.astype("int64") * 2**33 + hts
    ptr = np.searchsorted(hkey, w * 2**33 + ts, side="left")              # history = rows [start, ptr)
    start = np.searchsorted(hkey, w * 2**33, side="left")
    keep = ptr - start >= L
    rows, w, ts, ptr, start = rows[keep], w[keep], ts[keep], ptr[keep], start[keep]
    cid = np.array([cmap[str(x)] for x in d["cid_names"]], dtype="int32")[d["cid"][rows]]
    # rolling summary of the previous K orders
    S = np.zeros((len(rows), 11), "float32")
    ymo = np.clip(hmo, -0.3, 0.3)
    for a in range(0, len(rows), 50000):
        b = slice(a, a + 50000)
        k = np.arange(K, 0, -1)[None, :]
        j = ptr[b, None] - k
        v = j >= start[b, None]
        j = np.where(v, j, 0)
        now = ts[b, None]
        nv = v.sum(1)
        ek = v & (hres[j] < now) & ~np.isnan(hedge[j])
        mk_ = v & (hts[j] + H < now) & ~np.isnan(hmo[j])
        S[b, 0] = np.where(ek, np.nan_to_num(hedge[j]), 0).sum(1) / (ek.sum(1) + 20)     # past profit to resolution
        S[b, 1] = np.log1p(ek.sum(1)) / 3
        S[b, 2] = np.where(mk_, np.nan_to_num(ymo[j]), 0).sum(1) / (mk_.sum(1) + 20) / 0.01  # past 5-minute markout
        S[b, 3] = np.log1p(mk_.sum(1)) / 3
        S[b, 4] = (hcx[j] * v).sum(1) / nv                                               # typical price paid
        S[b, 5] = (hls[j] * v).sum(1) / nv / 3                                           # typical order size
        S[b, 6] = (hbuy[j] * v).sum(1) / nv
        S[b, 7] = np.log1p(ts[b] - hts[ptr[b] - L]) / 10                                 # time span of last 32 orders
        S[b, 8] = np.log1p(ts[b] - hts[np.maximum(ptr[b] - K, start[b])]) / 10           # ... of last 200
        S[b, 9] = np.log1p(nv) / 5
        S[b, 10] = ((hcid[j] == cid[b, None]) & v).sum(1) / nv                           # share in this same market
    np.savez("nn_data2.npz", ctx=d["ctx"][rows], mo300=d["mo300"][rows], ts=ts, ev=d["ev"][rows], cid=cid,
             dir=d["dir"][rows], wallet=w.astype("int32"), thin=np.column_stack(
                 [d["past_mean"][rows] / 0.01, np.log1p(d["past_n"][rows]) / 3, np.log1p(d["pos"][rows]) / 3]).astype("float32"),
             summ=S, ptr=ptr, start=start, T1=T1, T2=T2,
             h_ts=hts, h_cid=hcid, h_dir=hc["dir"], h_c=hcx, h_lsize=hls, h_buy=hbuy, h_mo=hmo, h_edge=hedge, h_res=hc["res"])
    tr, te = ts < T1 - H, ts >= T2
    print("step 2: %d labelled orders kept of %d by these wallets (train %d, validation %d, test %d), %.0fs"
          % (len(rows), len(keep), tr.sum(), (~tr & ~te).sum(), te.sum(), time.time() - t0))
    print("history orders available before each kept order: median %d" % np.median(ptr - start))


if __name__ == "__main__":
    budget = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9
    if "--part" in sys.argv:                  # read one block of 500 wallets only (lets blocks run in parallel)
        only = int(sys.argv[sys.argv.index("--part") + 1])
        step1a(1e9, only)
        sys.exit(0)
    if not os.path.exists("hist_cache.npz"):
        if step1a(budget):
            if budget > 1e8 or "--merge" in sys.argv:
                step1b()
        if budget < 1e8:
            sys.exit(0)
    if os.path.exists("hist_cache.npz") and (budget > 1e8 or "--join" in sys.argv):
        step2()
