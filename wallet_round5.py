#!/usr/bin/env python3
"""Round 5 (wrap-up): the model the results point to. 64-order windows, market category as an input,
pooled against attention, on all wallets and with the 936 held-out wallets never seen.

    python3 wallet_round5.py train            # 4 runs, resumable, uses the GPU. About 80 minutes on the M5 Max
    python3 wallet_round5.py report           # tables, appended to results.md

Why 64 orders: wallet_window_check.py showed that averaging the embeddings of consecutive 64-order pieces beats
encoders trained on 128- or 256-order windows. So longer evidence is handled here by averaging pieces, and every
run also saves piece embeddings for 128- and 256-order queries (wallets with at least 900 orders).
Settings as in round 4: layer norm, cosine schedule, temperature 0.05, width 256, 15,000 steps, seed 1.
"""
import os, sys, time
import numpy as np, torch
import wallet_types as WT
import wallet_sweep2 as S2
import wallet_round4 as R

R.PREFIX = "ckpt3/r5%s_" % ("test" if "--test" in sys.argv else "")
CONFIGS = []
for arch in ["pooled", "attention"]:
    CONFIGS += [("%s + category" % arch, dict(R.ARCH[arch], seed=1, cat=True)),
                ("%s + category, 3000 training wallets" % arch, dict(R.ARCH[arch], seed=1, cat=True, n_train=3000))]
# earlier runs without the category input, for comparison (same settings, seed 1)
OLD = {"pooled": "ckpt3/r4_pooled__seed_1", "attention": "ckpt3/r4_attention__seed_1",
       "pooled, 3000 training wallets": "ckpt3/r4_pooled__3000_training_wallets",
       "attention, 3000 training wallets": "ckpt3/r4_attention__3000_training_wallets"}
LONG = (128, 256)


def add_category(H):
    """One-hot market category appended to every order (one array; the base inputs are a view of it)."""
    z = np.load("market_category.npz")
    k = len(z["names"])
    F = np.zeros((len(H.F), WT.NF + k), "float32")
    F[:, :WT.NF] = H.F
    H.F = None
    for a in range(0, len(F), 2_000_000):
        c = z["cat"][H.cid[a:a + 2_000_000]]
        F[a + np.arange(len(c)), WT.NF + c] = 1
    H.F_cat, H.F_base = F, F[:, :WT.NF]


def grid(H, ok, part, L):
    lo = H.start[ok] if part == "train" else H.split[ok]
    hi = (H.split[ok] if part == "train" else H.start[ok] + H.n[ok]) - L
    return lo[:, None] + (np.linspace(0, 1, 8)[None, :] * (hi - lo)[:, None]).astype(int)


def pieces(stem, H, dev):
    """Embeddings of the consecutive 64-order pieces of 128- and 256-order windows (wallets with >= 900 orders)."""
    if os.path.exists(stem + "_pieces.npz") or not os.path.exists(stem + ".pt"):
        return
    ck = torch.load(stem + ".pt", weights_only=False, map_location="cpu")
    nf = ck["best_state"]["emb.0.weight"].shape[1]
    H.F = H.F_cat if nf > WT.NF else H.F_base
    net = S2.Encoder2(nf=nf, **ck["cfg"]); net.load_state_dict(ck["best_state"]); net = net.to(dev); net.eval()
    ok3 = H.ok[H.n[H.ok] >= S2.MIN_R3]
    out = {}
    with torch.no_grad():
        for L in LONG:
            for part, tag in (("train", "tr"), ("test", "te")):
                first = grid(H, ok3, part, L)
                out["%s%d" % (tag, L)] = np.stack([np.stack([WT.embed(net, H, first[:, k:k + 1] + 64 * j, 1024) for k in range(8)], 1)
                                                   for j in range(L // 64)], 2)          # wallets x 8 x pieces x d
    np.savez(stem + "_pieces.npz", **out)
    print("   piece embeddings saved for %s (%.0fs)" % (stem, time.time() - T0), flush=True)


def train(only, steps):
    dev = WT.pick_device()
    H = WT.Hist(); add_category(H)
    for name, cfg in CONFIGS:
        if only and name not in only:
            continue
        try:
            H.F = H.F_cat
            R.train_one(name, cfg, H, dev, steps or R.STEPS)
            pieces(R.fname(name), H, dev)
        except Exception as e:
            print("!! %s failed: %s: %s" % (name, type(e).__name__, e), flush=True)
    if "--test" not in sys.argv:
        for stem in OLD.values():
            try:
                pieces(stem, H, dev)
            except Exception as e:
                print("!! pieces for %s failed: %s: %s" % (stem, type(e).__name__, e), flush=True)
    print("round 5 finished")


def report():
    from wallet_tests import Hand, win, lda
    H = WT.Hist()
    rng = np.random.default_rng(0)
    T, V = R.TEST, R.VAL
    out = []

    def say(s=""):
        print(s, flush=True); out.append(s)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return "%+.1f (%+.1f to %+.1f)" % (100 * d.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975))

    def emb(stem):
        if not os.path.exists(stem + "_emb.npz"):
            return None
        z = np.load(stem + "_emb.npz")
        return z["tr"], z["te"]

    pc = lambda h, cols=T: "%.1f%%" % (100 * h[:, cols].mean())
    stems = {}                                   # (arch, category, held-out?) -> file stem
    for arch in ["pooled", "attention"]:
        stems[arch, False, False], stems[arch, False, True] = OLD[arch], OLD["%s, 3000 training wallets" % arch]
        stems[arch, True, False], stems[arch, True, True] = R.fname("%s + category" % arch), R.fname("%s + category, 3000 training wallets" % arch)
    rows = R.unseen_rows(H)
    say("\n# Round 5: market category as an input, pooled against attention (64-order windows, layer norm, cosine, temperature 0.05, %d steps, seed 1)\n" % R.STEPS)
    say("## A. All %d wallets (test = last 5 held-out windows)\n" % len(H.ok))
    say("| Encoder | Market category | Validation top-1 | Test top-1 | Test top-1, recent-weighted |\n|---|---|---|---|---|")
    for arch in ["pooled", "attention"]:
        for cat in (False, True):
            e = emb(stems[arch, cat, False])
            if e is not None:
                say("| %s | %s | %s | %s | %s |" % (arch, "yes" if cat else "no", pc(R.acc(*e), V), pc(R.acc(*e)), pc(R.acc(*e, R.RECENT))))
    for arch in ["pooled", "attention"]:
        a, b = emb(stems[arch, True, False]), emb(stems[arch, False, False])
        if a is not None and b is not None:
            say("- %s, with category minus without: test %s; recent-weighted %s" % (arch, ci((R.acc(*a) * 1.0 - R.acc(*b))[:, T].mean(1)), ci((R.acc(*a, R.RECENT) * 1.0 - R.acc(*b, R.RECENT))[:, T].mean(1))))
    a, b = emb(stems["attention", True, False]), emb(stems["pooled", True, False])
    if a is not None and b is not None:
        say("- With category, attention minus pooled: test %s; recent-weighted %s" % (ci((R.acc(*a) * 1.0 - R.acc(*b))[:, T].mean(1)), ci((R.acc(*a, R.RECENT) * 1.0 - R.acc(*b, R.RECENT))[:, T].mean(1))))

    say("\n## B. The %d wallets held out of training (encoders trained on the other 3,000)\n" % len(rows))
    say("| Encoder | Market category | Never saw these wallets: test top-1 | recent-weighted | Trained on them too: test top-1 | recent-weighted |\n|---|---|---|---|---|---|")
    for arch in ["pooled", "attention"]:
        for cat in (False, True):
            u, s = emb(stems[arch, cat, True]), emb(stems[arch, cat, False])
            if u is not None and s is not None:
                say("| %s | %s | %s | %s | %s | %s |" % (arch, "yes" if cat else "no", pc(R.acc(*u, rows=rows)), pc(R.acc(*u, R.RECENT, rows)), pc(R.acc(*s, rows=rows)), pc(R.acc(*s, R.RECENT, rows))))
    a, b = emb(stems["attention", True, True]), emb(stems["pooled", True, True])
    if a is not None and b is not None:
        say("- With category, never saw these wallets, attention minus pooled: test %s; recent-weighted %s" % (
            ci((R.acc(*a, rows=rows) * 1.0 - R.acc(*b, rows=rows))[:, T].mean(1)), ci((R.acc(*a, R.RECENT, rows) * 1.0 - R.acc(*b, R.RECENT, rows))[:, T].mean(1))))
    for arch in ["pooled", "attention"]:
        a, b = emb(stems[arch, True, True]), emb(stems[arch, False, True])
        if a is not None and b is not None:
            say("- %s, never saw these wallets, with category minus without: test %s" % (arch, ci((R.acc(*a, rows=rows) * 1.0 - R.acc(*b, rows=rows))[:, T].mean(1))))

    # C. more orders per query, by averaging 64-order pieces
    ok3 = H.ok[H.n[H.ok] >= S2.MIN_R3]; r3 = np.flatnonzero(np.isin(H.ok, ok3))
    say("\n## C. More orders per query: consecutive 64-order pieces averaged (%d wallets with at least %d orders; test top-1, equal-weight reference)\n" % (len(ok3), S2.MIN_R3))
    say("| Method | 64 orders | 128 orders | 256 orders |\n|---|---|---|---|")
    try:                                         # hand-built baseline given the same orders
        hand = Hand(H, H.grid(H.ok, "train", 4)); cells = []
        for L in (64,) + LONG:
            WT.W = L
            fg, fq, ff = hand.hist(win(H, grid(H, ok3, "train", L))), hand.hist(win(H, grid(H, ok3, "test", L))), hand.hist(win(H, H.grid(ok3, "train", 16)))
            cells.append(pc(R.top1(*lda(ff, fg.mean(1), fq))))
        say("| Histograms with a fitted metric, computed over the whole query | " + " | ".join(cells) + " |")
    except Exception as e:
        say("| Histograms with a fitted metric | failed: %s | | |" % e)
    WT.W = 64
    for arch in ["pooled", "attention"]:
        for cat in (False, True):
            stem = stems[arch, cat, False]
            e = emb(stem)
            if e is None or not os.path.exists(stem + "_pieces.npz"):
                continue
            z = np.load(stem + "_pieces.npz")
            cells = [pc(R.acc(e[0], e[1], rows=r3))]
            for L in LONG:
                cells.append(pc(R.top1(R.nrm(z["tr%d" % L].mean((1, 2))), R.nrm(z["te%d" % L].mean(2)))))
            say("| %s encoder%s | " % (arch, ", with category" if cat else "") + " | ".join(cells) + " |")
    say("- For reference, attention encoders trained on whole windows of that length (round 3): 46.8% / 54.0% / 57.7%; with category 49.5% / 55.4% / not run")
    missing = [n for n, _ in CONFIGS if emb(R.fname(n)) is None]
    if missing:
        say("\n- Not finished or failed: " + "; ".join(missing))
    if "--test" not in sys.argv:
        open("results.md", "a").write("\n".join(out) + "\n")


T0 = time.time()
if __name__ == "__main__":
    os.makedirs("ckpt3", exist_ok=True)
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if sys.argv[1] == "train":
        train([s for s in arg("--only", "").split(";") if s], int(arg("--steps", 0)))
    else:
        report()
