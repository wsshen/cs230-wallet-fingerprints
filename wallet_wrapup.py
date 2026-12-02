#!/usr/bin/env python3
"""Wrap-up checks that need no retraining (appends to results.md).

    python3 wallet_wrapup.py            # resumable; add --budget N to stop after N seconds and rerun to continue

1. Recency of the reference. Until now a wallet's reference vector was the plain mean of 8 windows spread evenly
   over its training period. Here the same 8 windows are weighted towards the most recent ones.
2. Does the embedding predict later results? Repeated for every saved encoder, to separate the effect of the
   temperature from the effect of attention between orders.
Per-window embeddings are cached in ckpt3/wrap_*.npz.
"""
import os, sys, time, warnings
import numpy as np, pandas as pd, torch
import wallet_types as WT
import wallet_sweep2 as S2
from wallet_tests import Hand, win, lda
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

T0 = time.time()
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9
RUNS = [  # label, checkpoint, family
    ("pooled, temperature 0.2", "s2_temperature_0_2", "pooled"),
    ("pooled, temperature 0.1 (round 1 base)", "s2_base", "pooled"),
    ("pooled, temperature 0.05", "s2_temperature_0_05", "pooled"),
    ("pooled, temperature 0.03", "s3_temperature_0_03", "pooled"),
    ("pooled, temperature 0.02", "s3_temperature_0_02", "pooled"),
    ("pooled, temperature 0.01", "s3_temperature_0_01", "pooled"),
    ("pooled, temperature 0.05, layer norm, cosine", "s3_temperature_0_05__layer_norm__cosine", "pooled"),
    ("pooled, temperature 0.05, cosine, 40,000 steps", "s3_temperature_0_05__40_000_steps__cosine", "pooled"),
    ("attention x2, temperature 0.1", "s2_attention_between_orders_x2", "attention"),
    ("attention x2, temperature 0.05, layer norm, cosine", "s3_temperature_0_05__attention_x2__layer_norm__cosine", "attention"),
    ("FINAL: attention x2, temperature 0.05, layer norm, cosine, 40,000 steps", "s3_temperature_0_05__attention_x2__layer_norm__cosine__40_000_steps", "attention"),
]
OLD = np.arange(7, -1, -1)                       # 7 = oldest training window, 0 = most recent
GALLERIES = [("all 8, equal weight (as before)", np.ones(8)), ("latest 4", (OLD < 4) * 1.0),
             ("recent-weighted, x0.7 per step back", 0.7 ** OLD), ("recent-weighted, x0.5 per step back", 0.5 ** OLD)]
EARLY = ("earliest 4 only", (OLD >= 4) * 1.0)
out = []


def say(s=""):
    print(s, flush=True); out.append(s)


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def top1(g, q):                                  # g (n, d), q (n, Q, d) -> hits (n, Q)
    return np.stack([(q[:, k] @ g.T).argmax(1) == np.arange(len(g)) for k in range(q.shape[1])], 1)


def window_embeddings(H, gtr, gte):
    """Embedding of each of the 8 training-period and 8 held-out windows, per encoder (cached)."""
    for _, f, _ in RUNS:
        p = "ckpt3/wrap_%s.npz" % f
        if os.path.exists(p):
            continue
        if time.time() - T0 > BUDGET:
            sys.exit("out of time; run again to continue")
        ck = torch.load("ckpt3/%s.pt" % f, weights_only=False, map_location="cpu")
        net = S2.Encoder2(**{k: v for k, v in ck["cfg"].items() if k in ("hid", "out", "depth", "norm", "drop", "std", "sab", "nf")})
        net.load_state_dict(ck["best_state"]); net.eval()
        with torch.no_grad():
            tr = np.stack([WT.embed(net, H, gtr[:, k:k + 1], 1024) for k in range(8)], 1)
            te = np.stack([WT.embed(net, H, gte[:, k:k + 1], 1024) for k in range(8)], 1)
        np.savez(p, tr=tr, te=te)
        print("  embedded %s (%.0fs)" % (f, time.time() - T0), flush=True)


def outcomes(H):
    usd = np.expm1(H.lsize); rows = []
    for a in H.ok:
        s, m, e = H.start[a], H.split[a], H.start[a] + H.n[a]; r = {}
        for tag, (i, j) in [("early", (s, m)), ("late", (m, e))]:
            ed = H.edge[i:j]; k = ~np.isnan(ed); sh = usd[i:j] / H.c[i:j]
            r[tag + "_edge"] = ed[k].mean() if k.sum() >= 20 else np.nan
            r[tag + "_roi"] = (sh[k] * ed[k]).sum() / max(usd[i:j][k].sum(), 1) if k.sum() >= 20 else np.nan
            r[tag + "_logvol"] = np.log1p(usd[i:j].sum())
            r[tag + "_pace"] = np.log((j - i) / ((H.ts[j - 1] - H.ts[i]) / 86400 + 1))
            mo = H.mo[i:j]; km = ~np.isnan(mo)
            r[tag + "_mo"] = mo[km].mean() if km.sum() >= 20 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def downstream(p, z):
    """Same protocol as wallet_tests2.downstream, embedding only."""
    kf = KFold(5, shuffle=True, random_state=0); res = []
    for t, past in [("late_edge", "early_edge"), ("late_roi", "early_roi"), ("late_mo", "early_mo"), ("late_logvol", "early_logvol"), ("late_pace", "early_pace")]:
        k = (p[t].notna() & p[past].notna()).values
        y = p[t].values[k]; y = np.clip(y, *np.quantile(y, [0.01, 0.99]))
        pred = cross_val_predict(make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 4, 13))), z[k], y, cv=kf)
        res.append(pd.Series(pred).rank().corr(pd.Series(y).rank()))
    k = (p.late_roi.notna() & p.early_roi.notna()).values; yb = (p.late_roi.values[k] > 0).astype(int)
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)), z[k], yb, cv=kf, method="predict_proba")[:, 1]
    return res + [roc_auc_score(yb, pr)]


def main():
    H = WT.Hist(); ok = H.ok
    gtr, gte = H.grid(ok, "train", 8), H.grid(ok, "test", 8)
    window_embeddings(H, gtr, gte)
    E = {f: np.load("ckpt3/wrap_%s.npz" % f) for _, f, _ in RUNS}
    V, T = S2.VAL, S2.TEST
    rng = np.random.default_rng(0)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return "%+.1f points (95%% interval %+.1f to %+.1f)" % (100 * d.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975))

    # hand-built baseline with the same references
    hand = Hand(H, H.grid(ok, "train", 4))
    fg, fq, ff = hand.hist(win(H, gtr)), hand.hist(win(H, gte)), hand.hist(win(H, H.grid(ok, "train", 16)))

    def hits(f, w):
        if f == "hist":
            g, q = lda(ff, (fg * w[None, :, None]).sum(1) / w.sum(), fq)
            return top1(g, q)
        return top1(nrm((E[f]["tr"] * w[None, :, None]).sum(1)), E[f]["te"])

    days = np.median((H.ts[H.split[ok]][:, None] - H.ts[gtr + WT.W // 2]) / 86400, 0)
    say("\n# Wrap-up checks (no retraining)\n")
    say("## Which past orders should a wallet be compared against?")
    say("So far each wallet's reference was the plain mean of 8 windows spread evenly over its training period "
        "(median %s days before the held-out period starts). The table weights the same 8 windows towards the most recent ones. "
        "Test = last 5 held-out windows, %d wallets; the weighting is chosen on the validation windows (first 3)." % (", ".join("%.0f" % d for d in days), len(ok)))
    say("\n| Method | " + " | ".join(n for n, _ in GALLERIES) + " | Chosen on validation | " + EARLY[0] + " |\n|---|" + "---|" * (len(GALLERIES) + 2))
    chosen = {}
    for name, f in [("Histograms with a fitted metric (best hand-built)", "hist")] + [(n, f) for n, f, _ in RUNS if "0.2" not in n and "0.02" not in n and "0.01" not in n and "0.03" not in n]:
        hs = [hits(f, w) for _, w in GALLERIES]
        best = int(np.argmax([h[:, V].mean() for h in hs])); chosen[f] = (hs[0], hs[best])
        say("| %s | " % name + " | ".join("%.1f%%" % (100 * h[:, T].mean()) for h in hs) + " | **%.1f%%** (%s) | %.1f%% |" % (
            100 * hs[best][:, T].mean(), GALLERIES[best][0].split(",")[0] + ("," + GALLERIES[best][0].split(",")[1] if "x0" in GALLERIES[best][0] else ""), 100 * hits(f, EARLY[1])[:, T].mean()))
    fin, ln = RUNS[-1][1], "s3_temperature_0_05__layer_norm__cosine"
    say("")
    say("- Final encoder, recent-weighted reference minus equal weights: " + ci((chosen[fin][1] - chosen[fin][0] * 1.0)[:, T].mean(1)))
    say("- Final encoder minus best hand-built method, both with their chosen reference: " + ci((chosen[fin][1] * 1.0 - chosen["hist"][1])[:, T].mean(1)))
    say("- Final (attention) encoder minus pooled encoder with layer norm and cosine, equal weights: " + ci((chosen[fin][0] * 1.0 - chosen[ln][0])[:, T].mean(1)))
    say("- Final (attention) encoder minus pooled encoder with layer norm and cosine, both with their chosen reference: " + ci((chosen[fin][1] * 1.0 - chosen[ln][1])[:, T].mean(1)))
    h = chosen[fin][1]
    say("- Final encoder, chosen reference, top-1 for each held-out window, earliest to latest: " + ", ".join("%.1f%%" % (100 * h[:, k].mean()) for k in range(8)))
    zq = nrm(E[fin]["te"].mean(1))
    say("- If the query is the mean of all 8 held-out windows instead of a single window (final encoder, equal-weight reference): top-1 %.1f%%" % (
        100 * top1(nrm(E[fin]["tr"].mean(1)), zq[:, None]).mean()))

    say("\n## Does the embedding predict later results? Every saved encoder")
    say("Same protocol as before (inputs from the first 70%% of a wallet's orders, targets from the last 30%%, ridge regression, 5-fold, rank correlation; last column is the area under the ROC curve for being profitable later). Embedding only, equal-weight reference. %d wallets.\n" % len(ok))
    say("| Encoder | Test top-1 | Profit per share | Return on stake | 5-minute markout | Volume | Orders per day | Profitable later (AUC) |\n|---|---|---|---|---|---|---|---|")
    p = outcomes(H); fam = {"pooled": [], "attention": []}
    for name, f, family in RUNS:
        z = nrm(E[f]["tr"].mean(1)); d = downstream(p, z); fam[family].append(d)
        say("| %s | %.1f%% | " % (name, 100 * top1(z, E[f]["te"])[:, T].mean()) + " | ".join("%.3f" % v for v in d) + " |")
    say("")
    for family, rows in fam.items():
        r = np.array(rows)
        say("- %s encoders (%d runs): profit per share %.3f to %.3f, return on stake %.3f to %.3f, markout %.3f to %.3f" % (
            family.capitalize(), len(r), r[:, 0].min(), r[:, 0].max(), r[:, 1].min(), r[:, 1].max(), r[:, 2].min(), r[:, 2].max()))
    open("results.md", "a").write("\n".join(out) + "\n")
    print("\nappended to results.md")


if __name__ == "__main__":
    main()
