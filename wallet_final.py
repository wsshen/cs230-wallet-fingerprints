#!/usr/bin/env python3
"""Reruns the earlier analyses on the final encoder (appends to results.md).

    python3 wallet_final.py embed       # embeddings of every wallet (cached in ckpt3/final_emb.npz; resumable)
    python3 wallet_final.py baselines   # final model vs hand-built methods, new test protocol
    python3 wallet_final.py linking     # linked-wallet candidates and their independent evidence
    python3 wallet_final.py split       # synthetic split wallets
    python3 wallet_final.py downstream  # predicting later results
    python3 wallet_final.py unseen      # wallets never seen in training (needs: wallet_sweep2.py train --round2 --unseen)
Add --budget N to stop after N seconds (the attention model is slow on a CPU); rerun to continue.
"""
import os, sys, time
import numpy as np, torch
import wallet_types as WT
import wallet_sweep2 as S2

FINAL = "temperature 0.05, attention x2, layer norm, cosine, 40,000 steps"   # chosen on validation
CK = "ckpt3/s3_" + "".join(ch if ch.isalnum() else "_" for ch in FINAL) + ".pt"
EMB = "ckpt3/final_emb.npz"
T0 = time.time()
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9
out = []


def say(s=""):
    print(s); out.append(s)


def load_final():
    ck = torch.load(CK, weights_only=False, map_location="cpu")
    net = S2.Encoder2(**ck["cfg"]); net.load_state_dict(ck["best_state"]); net.eval()
    return net, ck


def embed():
    """Embeddings of 8 training-period and 8 held-out windows per wallet, in cached blocks."""
    H = WT.Hist()
    net, _ = load_final()
    ok = H.ok
    gtr, gte = H.grid(ok, "train", 8), H.grid(ok, "test", 8)
    for b in range(0, len(ok), 200):
        part = "ckpt3/final_emb_%d.npz" % b
        if os.path.exists(part):
            continue
        if time.time() - T0 > BUDGET:
            sys.exit("out of time; run again to continue")
        np.savez(part, g=WT.embed(net, H, gtr[b:b + 200], 1024),
                 q=np.stack([WT.embed(net, H, gte[b:b + 200, k:k + 1], 1024) for k in range(8)], 1),
                 te=WT.embed(net, H, gte[b:b + 200], 1024))
        print("  block %d done (%.0fs)" % (b, time.time() - T0), flush=True)
    z = [np.load("ckpt3/final_emb_%d.npz" % b) for b in range(0, len(ok), 200)]
    np.savez(EMB, g=np.concatenate([p["g"] for p in z]), q=np.concatenate([p["q"] for p in z]),
             te=np.concatenate([p["te"] for p in z]))
    print("embeddings saved")


def baselines():
    from wallet_tests import Hand, win, zscore, lda, rank_eval
    H = WT.Hist()
    e = np.load(EMB)
    ok = H.ok
    gtr, gte = H.grid(ok, "train", 8), H.grid(ok, "test", 8)[:, S2.TEST]
    hand = Hand(H, H.grid(ok, "train", 4))
    xg, xq, xf = win(H, gtr), win(H, gte), win(H, H.grid(ok, "train", 16))
    rows = []
    for name, fn in [("Window means and spreads", hand.moments), ("Histograms of every input + two joint histograms", hand.hist)]:
        fg, fq, ff = fn(xg), fn(xq), fn(xf)
        rows.append((name, rank_eval(*zscore(fg.mean(1), fq))))
        rows.append((name + ", with a fitted metric (LDA)", rank_eval(*lda(ff, fg.mean(1), fq))))
    for name, f in [("Round 1 base encoder (width 256, temperature 0.1)", "ckpt3/s2_base_eval.npz")]:
        z = np.load(f); rows.append((name, (z["h1"][:, S2.TEST], z["h10"][:, S2.TEST])))
    rows.append(("Final encoder (attention x2, layer norm, cosine, temperature 0.05)", rank_eval(e["g"], e["q"][:, S2.TEST])))
    say("\n# Final encoder: re-run of the earlier analyses\n")
    say("Final encoder: %s, best weights by validation." % FINAL)
    say("\n## Learned vs hand-built, on the new test (last 5 held-out windows per wallet, %d wallets, %d queries)\n" % (len(ok), 5 * len(ok)))
    say("| Method | Top-1 | Top-10 |\n|---|---|---|")
    for name, (h1, h10) in rows:
        say("| %s | %.1f%% | %.1f%% |" % (name, 100 * h1.mean(), 100 * h10.mean()))
    rng = np.random.default_rng(0)
    best = max(rows[:4], key=lambda r: r[1][0].mean())
    d = rows[-1][1][0].mean(1) - best[1][0].mean(1)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    say("\n- Final encoder minus the best hand-built method: %+.1f points (95%% interval %+.1f to %+.1f)" % (100 * d.mean(), *(100 * np.percentile(bs, [2.5, 97.5]))))
    say("- Drift: top-1 for each held-out window, earliest to latest: " + ", ".join("%.1f%%" % (100 * x) for x in rank_eval(e["g"], e["q"])[0].mean(0)))


def linking():
    import wallet_dig as D
    H = WT.Hist()
    e = np.load(EMB)
    D.out.clear()
    D.linking(H, e["g"], e["te"])
    out.extend(["\n## Linked wallets, final encoder"] + D.out[1:])
    import pandas as pd
    a = pd.read_csv("linked_pairs.csv"); b = pd.read_csv("linked_pairs_first_model.csv")
    key = lambda df: set(map(frozenset, zip(df.wallet_a, df.wallet_b)))
    sa, sb = key(a), key(b)
    strong = lambda df: key(df[(df.same_minute_share > 0.10) & (df.market_jaccard > 0.10)])
    say("- Overlap with the first encoder's candidates: %d of %d pairs are shared; of the strongly confirmed pairs, %d of %d are shared"
        % (len(sa & sb), len(sa), len(strong(a) & strong(b)), len(strong(a))))
    for line in out[-len(D.out):]:
        print(line)


def split():
    """One split mode per process (memory): --mode order | market."""
    import wallet_tests2 as T2
    from types import SimpleNamespace                  # only wallet boundaries are needed: skip the big feature matrix
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "order"
    raw = np.load("hist_cache.npz")
    base = {k: raw[k] for k in T2.KEYS}
    del raw
    w = base["w"]
    start = np.searchsorted(w, np.arange(int(w.max()) + 1))
    n = np.diff(np.r_[start, len(w)])
    H0 = SimpleNamespace(start=start, n=n, ok=np.flatnonzero(n >= WT.MIN_ORDERS))
    net, _ = load_final()
    label = {"order": "Each order assigned at random", "market": "Each market assigned to one half"}[mode]
    if mode == "order":
        say("\n## Split wallets, final encoder (note: it trained on these wallets' early orders)\n")
        say("| How the wallet was split | Method | A half's nearest neighbour is its twin | Both halves pick each other | Recovered at similarity 0.95 |\n|---|---|---|---|---|")
    r = T2.split_test(base, H0, net, mode, np.random.default_rng(0 if mode == "order" else 1), free=True, bs=512)
    for name, (hit, both, rows, npair, nent) in r.items():
        r95 = [nt for tau, nf, nt in rows if tau == 0.95][0]
        say("| %s | %s | %.1f%% | %.1f%% | %.0f%% |" % (label, name, 100 * hit, 100 * both, 100 * r95 / npair))


def downstream():
    import wallet_tests2 as T2
    H = WT.Hist()
    e = np.load(EMB)
    T2.out.clear()
    T2.downstream(H, None, np.random.default_rng(0), z=e["g"])
    out.extend([l.replace("## Test 12: does the embedding", "## Final encoder: does the embedding") for l in T2.out])


def unseen():
    """Final configuration trained without 936 wallets, tested on exactly those wallets."""
    from wallet_tests import Hand, win, lda, rank_eval, load
    H = WT.Hist()
    un = WT.unseen_wallets(H)
    seen = np.setdiff1d(H.ok, un)
    gtr, gte = H.grid(un, "train", 8), H.grid(un, "test", 8)
    net_all, _ = load_final()
    ck = torch.load("ckpt3/s3_final_model__936_wallets_never_seen.pt", weights_only=False, map_location="cpu")
    net_un = S2.Encoder2(**ck["cfg"]); net_un.load_state_dict(ck["best_state"]); net_un.eval()
    rows = []
    hand = Hand(H, H.grid(H.ok, "train", 4))
    fg, fq, ff = hand.hist(win(H, gtr)), hand.hist(win(H, gte)), hand.hist(win(H, H.grid(seen, "train", 16)))
    rows.append(("Histograms with a fitted metric (best hand-built; metric fitted on the other wallets)", rank_eval(*lda(ff, fg.mean(1), fq))))
    rows.append(("First pooled encoder, never saw these wallets", rank_eval(WT.embed(load("pool", "ckpt3/encoder_pool_unseen.pt"), H, gtr),
                 np.stack([WT.embed(load("pool", "ckpt3/encoder_pool_unseen.pt"), H, gte[:, k:k + 1]) for k in range(8)], 1))))
    for name, net in [("Final encoder, trained on these wallets' early orders", net_all), ("Final encoder, never saw these wallets", net_un)]:
        g = WT.embed(net, H, gtr, 1024)
        q = np.stack([WT.embed(net, H, gte[:, k:k + 1], 1024) for k in range(8)], 1)
        rows.append((name, rank_eval(g, q)))
    say("\n## Final encoder on wallets it never saw (%d wallets; chance top-1 %.2f%%)\n" % (len(un), 100 / len(un)))
    say("| Method | Test top-1 (last 5 windows) | Test top-10 | Top-1, all 8 held-out windows |\n|---|---|---|---|")
    for name, (h1, h10) in rows:
        say("| %s | %.1f%% | %.1f%% | %.1f%% |" % (name, 100 * h1[:, S2.TEST].mean(), 100 * h10[:, S2.TEST].mean(), 100 * h1.mean()))
    rng = np.random.default_rng(0)
    for a, b in [(3, 2), (3, 0)]:
        d = rows[a][1][0][:, S2.TEST].mean(1) - rows[b][1][0][:, S2.TEST].mean(1)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        say("- %s minus %s: %+.1f points (95%% interval %+.1f to %+.1f)" % (rows[a][0], rows[b][0].split(" (")[0].lower(), 100 * d.mean(), *(100 * np.percentile(bs, [2.5, 97.5]))))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd != "embed" and not os.path.exists(EMB):
        sys.exit("run 'python3 wallet_final.py embed' first")
    {"embed": embed, "unseen": unseen, "baselines": baselines, "linking": linking, "split": split, "downstream": downstream}[cmd]()
    if cmd != "embed":
        open("results.md", "a").write("\n".join(out) + "\n")
