#!/usr/bin/env python3
"""Numbers and figure data in the report that no other script writes. Nothing is trained here.

    python3 report_extras.py stats      # dataset statistics quoted in the Dataset section
    python3 report_extras.py overlap    # main result, split by whether a wallet's held-out windows overlap
    python3 report_extras.py figure     # fig_data.npz for make_figures.py (Figure 1) and the numbers in its caption

Needs hist_cache.npz; "overlap" and "figure" also need the embeddings saved by wallet_wrapup.py, wallet_final.py
and wallet_round4.py in ckpt3/.
"""
import sys, datetime, warnings
import numpy as np
import wallet_types as WT
import wallet_round4 as R

warnings.filterwarnings("ignore")
FINAL = "ckpt3/wrap_s3_temperature_0_05__attention_x2__layer_norm__cosine__40_000_steps.npz"   # per-window embeddings
T = R.TEST


def stats(H):
    ok = H.ok
    m = np.zeros(len(H.w), bool)
    for a in ok:
        m[H.start[a]:H.start[a] + H.n[a]] = True
    _, c = np.unique(H.cid[m], return_counts=True)
    day = lambda x: datetime.datetime.utcfromtimestamp(int(x)).strftime("%Y-%m-%d")
    tr = H.split[ok] - H.start[ok]; ho = H.n[ok] - tr
    mk = [len(np.unique(H.cid[H.start[a]:H.start[a] + H.n[a]])) for a in ok]
    span = np.array([(H.ts[H.start[a] + H.n[a] - 1] - H.ts[H.start[a]]) / 86400 for a in ok])
    print("wallets pulled: %d; with at least %d orders: %d (dropped %d)" % (len(H.n), WT.MIN_ORDERS, len(ok), len(H.n) - len(ok)))
    print("orders: %d in %d distinct markets, %s to %s" % (m.sum(), len(c), day(H.ts[m].min()), day(H.ts[m].max())))
    print("orders per wallet: median %d, range %d to %d; markets per wallet: median %d; days covered: median %.0f" % (
        np.median(H.n[ok]), H.n[ok].min(), H.n[ok].max(), np.median(mk), np.median(span)))
    print("orders per market: median %d, mean %.1f, largest %d; markets with a single order: %.0f%%" % (np.median(c), c.mean(), c.max(), 100 * (c == 1).mean()))
    print("training-period orders: %d (median %d per wallet); held-out orders: %d (median %d)" % (tr.sum(), np.median(tr), ho.sum(), np.median(ho)))
    print("validation queries: %d; test queries: %d; training pairs in 15,000 steps of 512 wallets: %d" % (3 * len(ok), 5 * len(ok), 15000 * 512))


def hand_built(H):
    """Hit matrix of the best hand-built method (histograms, LDA distance), equal weights."""
    from wallet_tests import Hand, win, lda
    ok = H.ok
    hand = Hand(H, H.grid(ok, "train", 4))
    fg, fq = hand.hist(win(H, H.grid(ok, "train", 8))), hand.hist(win(H, H.grid(ok, "test", 8)))
    ff = hand.hist(win(H, H.grid(ok, "train", 16)))
    return fg, fq, ff, lda


def overlap(H):
    ok = H.ok
    gte = H.grid(ok, "test", 8)
    ov = gte[:, 3] < gte[:, 2] + WT.W            # neighbouring held-out windows share orders (fewer than 512 held-out orders)
    z = np.load(FINAL)
    h = R.acc(z["tr"], z["te"]); hr = R.acc(z["tr"], z["te"], R.RECENT)
    fg, fq, ff, lda = hand_built(H)
    hh = R.top1(*lda(ff, fg.mean(1), fq))
    ho = H.n[ok] - (H.split[ok] - H.start[ok])
    print("smallest wallet: %d orders, %d held out; its window starts: %s" % (H.n[ok].min(), ho.min(), (gte[np.argmin(ho)] - H.split[ok][np.argmin(ho)]).tolist()))
    for name, k in [("all wallets", np.ones(len(ok), bool)), ("windows overlap", ov), ("windows separate", ~ov)]:
        print("%-17s %4d wallets (%.1f%%): final encoder %.1f%% (recent weights %.1f%%), best hand-built %.1f%%" % (
            name, k.sum(), 100 * k.mean(), 100 * h[k][:, T].mean(), 100 * hr[k][:, T].mean(), 100 * hh[k][:, T].mean()))


def figure(H, out):
    from sklearn.manifold import TSNE
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import cross_val_predict
    ok = H.ok
    gte = H.grid(ok, "test", 8)
    d = dict(days=np.median((H.ts[gte + WT.W // 2] - H.ts[H.split[ok]][:, None]) / 86400, 0))
    # (a) accuracy of each held-out window, final encoder and best hand-built method, equal and recent weights
    z = np.load(FINAL)
    d["fin_eq"], d["fin_rec"] = R.acc(z["tr"], z["te"]).mean(0), R.acc(z["tr"], z["te"], R.RECENT).mean(0)
    fg, fq, ff, lda = hand_built(H)
    w7 = 0.7 ** np.arange(7, -1, -1)
    d["hist_eq"] = R.top1(*lda(ff, fg.mean(1), fq)).mean(0)
    d["hist_rec"] = R.top1(*lda(ff, (fg * w7[None, :, None]).sum(1) / w7.sum(), fq)).mean(0)
    # (b) learning curve on the 936 wallets held out of training
    rows = R.unseen_rows(H)
    load = lambda name: [np.load(R.fname(name) + "_emb.npz")[k] for k in ("tr", "te")]
    d["lc_n"] = np.array(R.SIZES)
    d["lc_eq"] = np.array([R.acc(*load("pooled, %d training wallets" % k), rows=rows)[:, T].mean() for k in R.SIZES])
    d["lc_att"] = np.array([R.acc(*load("attention, %d training wallets" % k), rows=rows)[:, T].mean() for k in R.SIZES])
    # (c) map of the final encoder's reference vectors, coloured by the wallet's median time to resolution
    g = np.load("ckpt3/final_emb.npz")["g"]
    hor, size = [], []
    for a in ok:
        F = H.F[H.start[a]:H.split[a]]
        known = F[:, 9] > 0
        hor.append(np.median(F[known, 8]) * 15 if known.any() else np.nan)
        size.append(np.median(H.lsize[H.start[a]:H.split[a]]))
    d["st_horizon"] = np.array(hor)
    d["xy"] = TSNE(2, metric="cosine", perplexity=40, init="pca", random_state=0).fit_transform(g).astype("float32")
    np.savez(out, **d)
    for name, v in [("time to resolution", np.array(hor)), ("order size", np.array(size))]:
        k = ~np.isnan(v)
        p = cross_val_predict(RidgeCV(np.logspace(-2, 3, 11)), g[k], v[k], cv=5)
        print("linear readout of %s from the embedding: R2 = %.2f" % (name, 1 - ((p - v[k]) ** 2).sum() / ((v[k] - v[k].mean()) ** 2).sum()))
    print("k-means silhouette of the reference vectors:", ", ".join("k=%d: %.3f" % (k, silhouette_score(g, KMeans(k, n_init=5, random_state=0).fit_predict(g), metric="cosine")) for k in (3, 4, 6, 8, 10)))
    print("median days after the training period, per held-out window:", np.round(d["days"], 1).tolist())
    print("wrote", out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd not in ("stats", "overlap", "figure"):
        sys.exit(__doc__)
    H = WT.Hist()
    if cmd == "stats":
        stats(H)
    elif cmd == "overlap":
        overlap(H)
    else:
        figure(H, sys.argv[2] if len(sys.argv) > 2 else "fig_data.npz")
