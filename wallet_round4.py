#!/usr/bin/env python3
"""Round 4 (wrap-up): random seeds, how the two windows of a pair are drawn, and a learning curve.

    python3 wallet_round4.py train            # every unfinished run (resumable; uses the GPU). About 5 hours on the M5 Max
    python3 wallet_round4.py train --fast     # the pooled encoder only: about 1 hour
    python3 wallet_round4.py report           # tables, appended to results.md (works with whatever has finished)

Two encoders, both with layer norm, cosine schedule, temperature 0.05, width 256, 15,000 steps:
"pooled" (orders encoded one by one, then pooled) and "attention" (two self-attention blocks between orders first).

  A. Seeds       three seeds each. Earlier runs never fixed a seed, so every comparison so far was one run against one run.
  B. Pairs       how the two windows of a training pair are drawn from a wallet's training orders:
                 "near" (right after each other), "uniform" (anywhere, as before), "far" (at least half the span apart).
  C. Wallets     trained on 750 / 1,500 / 3,000 wallets and tested on the 936 wallets none of them sees.

The pooled runs come first, so an interrupted sweep is still useful. Every run saves the embedding of each of the
8 training-period and 8 held-out windows of every wallet (ckpt3/r4_*_emb.npz); the report needs nothing else.
"""
import os, sys, time, math
import numpy as np, torch, torch.nn.functional as Fn
import wallet_types as WT
import wallet_sweep2 as S2

STEPS, EVAL_EVERY = 15000, 1000
VAL, TEST = S2.VAL, S2.TEST
POOLED = dict(S2.BASE, norm=True, sched=True, temp=0.05)
ARCH = {"pooled": POOLED, "attention": dict(POOLED, sab=2)}
SEEDS, SIZES, POS = [1, 2, 3], [750, 1500, 3000], ["near", "far"]
CONFIGS = []
for arch in ["pooled", "attention"]:
    if arch == "attention" and "--fast" in sys.argv:
        continue
    CONFIGS += [("%s, seed %d" % (arch, s), dict(ARCH[arch], seed=s)) for s in SEEDS]
    CONFIGS += [("%s, %s pairs" % (arch, p), dict(ARCH[arch], seed=1, pos=p)) for p in POS]
    CONFIGS += [("%s, %d training wallets" % (arch, k), dict(ARCH[arch], seed=1, n_train=k)) for k in SIZES]
PREFIX = "ckpt3/r4%s_" % ("test" if "--test" in sys.argv else "")
fname = lambda name: PREFIX + "".join(ch if ch.isalnum() else "_" for ch in name)
RECENT = 0.5 ** np.arange(7, -1, -1)             # reference weights: x0.5 for every window further back (chosen on validation earlier)
EQUAL, STALE = np.ones(8), (np.arange(8) < 4) * 1.0


def pair_offsets(H, wallets, rng, pos="uniform"):
    """Start positions (within the wallet's training orders) of two non-overlapping windows."""
    W = WT.W
    s = H.split[wallets] - H.start[wallets] - 2 * W          # slack: training orders beyond the two windows
    u, v = rng.random(len(wallets)), rng.random(len(wallets))
    if pos == "near":                                        # second window starts 0..W orders after the first ends
        a = (u * (s + 1)).astype(int)
        b = a + W + (v * (np.minimum(W, s - a) + 1)).astype(int)
    elif pos == "far":                                       # at least half of the slack lies between the windows
        a = (u * (s // 2 + 1)).astype(int)
        b = a + W + (s + 1) // 2 + (v * (s // 2 - a + 1)).astype(int)
    else:                                                    # exactly what Hist.pair does
        a = (u * (s + 1)).astype(int)
        b = a + W + (v * (s - a + 1)).astype(int)
    return a, b


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def top1(g, q):                                  # g (n, d), q (n, Q, d) -> hits (n, Q)
    return np.stack([(q[:, k] @ g.T).argmax(1) == np.arange(len(g)) for k in range(q.shape[1])], 1)


def acc(tr, te, w=EQUAL, rows=None):
    """Hit matrix (wallets x 8 held-out windows); the reference is the weighted mean of the 8 training windows."""
    if rows is not None:
        tr, te = tr[rows], te[rows]
    return top1(nrm((tr * w[None, :, None]).sum(1)), te)


def window_emb(net, H, bs):
    ok = H.ok
    gtr, gte = H.grid(ok, "train", 8), H.grid(ok, "test", 8)
    with torch.no_grad():
        return (np.stack([WT.embed(net, H, gtr[:, k:k + 1], bs) for k in range(8)], 1),
                np.stack([WT.embed(net, H, gte[:, k:k + 1], bs) for k in range(8)], 1))


def unseen_rows(H):
    return np.flatnonzero(np.isin(H.ok, WT.unseen_wallets(H)))


def train_one(name, cfg, H, dev, steps):
    path, done = fname(name) + ".pt", fname(name) + "_emb.npz"
    torch.manual_seed(cfg["seed"])
    net = S2.Encoder2(nf=H.F.shape[1], **cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    step, log, best, best_state = 0, [], -1.0, None
    if os.path.exists(path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        if ck["step"] >= steps and os.path.exists(done):
            return
        net.load_state_dict(ck["net"]); opt.load_state_dict(WT.move(ck["opt"], dev))
        step, log, best, best_state = ck["step"], ck["log"], ck["best"], ck["best_state"]
    n_par = sum(p.numel() for p in net.parameters())
    print("== %s: %d parameters, device %s, resume step %d" % (name, n_par, dev, step), flush=True)
    rng = np.random.default_rng(1000 * cfg["seed"] + step)
    pool, judge = H.ok, None                     # wallets trained on; rows used to pick the best step (None = all)
    if cfg.get("n_train"):                       # nested random subsets of the wallets outside the 936 held-out ones
        rest = np.setdiff1d(H.ok, WT.unseen_wallets(H))
        pool, judge = np.sort(np.random.default_rng(11).permutation(rest)[:cfg["n_train"]]), unseen_rows(H)
    eval_bs = max(32, 4096 * 64 // cfg["hid"])
    run, n, t0 = torch.zeros((), device=dev), 0, time.time()
    while step < steps:
        lr = 1e-3 * min(1, (step + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
        for gp in opt.param_groups:
            gp["lr"] = lr
        wl = rng.choice(pool, cfg["bs"], replace=False)
        a, b = pair_offsets(H, wl, rng, cfg.get("pos", "uniform"))
        za, zb = net(H.windows(H.start[wl] + a).to(dev)), net(H.windows(H.start[wl] + b).to(dev))
        logits = za @ zb.T / cfg["temp"]
        y = torch.arange(len(wl), device=dev)
        loss = (Fn.cross_entropy(logits, y) + Fn.cross_entropy(logits.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1; run += loss.detach(); n += 1
        if step % EVAL_EVERY == 0 or step == steps:
            h = acc(*window_emb(net, H, eval_bs), rows=judge)
            val = float(h[:, VAL].mean())
            log.append((step, float(run) / n, val, float(h[:, TEST].mean())))
            run, n = torch.zeros((), device=dev), 0
            if val > best:                       # keep the weights that do best on the validation windows
                best, best_state = val, WT.move(net.state_dict(), "cpu")
            torch.save({"net": WT.move(net.state_dict(), "cpu"), "opt": WT.move(opt.state_dict(), "cpu"), "step": step,
                        "log": log, "best": best, "best_state": best_state, "cfg": cfg, "params": n_par}, path)
            print("   step %5d  loss %.3f  validation top-1 %.3f  (%.0fs)" % (step, log[-1][1], val, time.time() - t0), flush=True)
    net.load_state_dict(best_state)
    tr, te = window_emb(net, H, eval_bs)
    np.savez(done, tr=tr, te=te, params=n_par, best_step=max(log, key=lambda l: l[2])[0])


def train(only, steps):
    dev = WT.pick_device()
    H = WT.Hist()
    for name, cfg in CONFIGS:
        if only and name not in only:
            continue
        try:
            train_one(name, cfg, H, dev, steps or STEPS)
        except Exception as e:                   # e.g. an operation the Apple GPU does not support
            print("!! %s failed: %s: %s" % (name, type(e).__name__, e), flush=True)
    print("round 4 finished")


def report():
    from wallet_tests import Hand, win, lda
    H = WT.Hist()
    rng = np.random.default_rng(0)
    out = []

    def say(s=""):
        print(s, flush=True); out.append(s)

    def load(name):
        if not os.path.exists(fname(name) + "_emb.npz"):
            return None
        z = np.load(fname(name) + "_emb.npz")
        return z["tr"], z["te"]

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return "%+.1f (%+.1f to %+.1f)" % (100 * d.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975))

    pc = lambda h, cols=TEST: "%.1f%%" % (100 * h[:, cols].mean())
    archs = [a for a in ARCH if load("%s, seed 1" % a) is not None]
    say("\n# Round 4: seeds, how pairs are drawn, number of training wallets (layer norm, cosine, temperature 0.05, width 256, %d steps)\n" % STEPS)
    say("- Validation = first 3 held-out windows per wallet, test = last 5. \"Recent-weighted\" = the reference weights the 8 training-period windows x0.5 for every step back; \"old reference\" = only the earliest 4 of them.")

    # A. seeds
    say("\n## A. Random seeds (%d wallets)\n" % len(H.ok))
    say("| Encoder | Run | Validation top-1 | Test top-1 | Test top-1, recent-weighted | Test top-1, old reference |\n|---|---|---|---|---|---|")
    earlier = {"pooled": "ckpt3/wrap_s3_temperature_0_05__layer_norm__cosine.npz",
               "attention": "ckpt3/wrap_s3_temperature_0_05__attention_x2__layer_norm__cosine.npz"}
    stats = {}
    for a in archs:
        runs = [("seed %d" % s, load("%s, seed %d" % (a, s))) for s in SEEDS]
        if os.path.exists(earlier[a]):
            z = np.load(earlier[a]); runs = [("earlier run (no fixed seed)", (z["tr"], z["te"]))] + runs
        runs = [(n, e) for n, e in runs if e is not None]
        v = np.array([[acc(*e)[:, VAL].mean(), acc(*e)[:, TEST].mean(), acc(*e, RECENT)[:, TEST].mean(), acc(*e, STALE)[:, TEST].mean()] for _, e in runs])
        for (n, _), r in zip(runs, v):
            say("| %s | %s | " % (a, n) + " | ".join("%.1f%%" % (100 * x) for x in r) + " |")
        if len(v) > 1:
            say("| %s | **mean ± sd of %d runs** | " % (a, len(v)) + " | ".join("**%.1f ± %.1f**" % (100 * m, 100 * s) for m, s in zip(v.mean(0), v.std(0, ddof=1))) + " |")
        stats[a] = v
    if len(stats) == 2 and min(len(v) for v in stats.values()) > 1:
        p, t = stats["pooled"], stats["attention"]
        se = np.sqrt(p.var(0, ddof=1) / len(p) + t.var(0, ddof=1) / len(t))
        d = t.mean(0) - p.mean(0)
        say("\n- Attention minus pooled, means over runs: test %+.1f points (standard error %.1f); recent-weighted %+.1f (%.1f); old reference %+.1f (%.1f)" % (
            100 * d[1], 100 * se[1], 100 * d[2], 100 * se[2], 100 * d[3], 100 * se[3]))
    say("- Reading: a difference between two single runs that is smaller than about twice the sd above is not established.")

    # B. how the pair is drawn
    say("\n## B. How the two windows of a training pair are drawn\n")
    wl = rng.choice(H.ok, 20000)
    gap = {}
    for p in ["near", "uniform", "far"]:
        a, b = pair_offsets(H, wl, rng, p)
        gap[p] = np.median((H.ts[H.start[wl] + b + WT.W // 2] - H.ts[H.start[wl] + a + WT.W // 2]) / 86400)
    say("| Encoder | Pairs | Median days between the two windows | Test top-1 | Recent-weighted | Old reference | First held-out window | Last held-out window | Test vs uniform (95% interval) | Old reference vs uniform |\n|---|---|---|---|---|---|---|---|---|---|")
    for a in archs:
        base = load("%s, seed 1" % a)
        for p in ["near", "uniform", "far"]:
            e = base if p == "uniform" else load("%s, %s pairs" % (a, p))
            if e is None:
                continue
            h, hb = acc(*e), acc(*base)
            d1 = "reference" if p == "uniform" else ci((h * 1.0 - hb)[:, TEST].mean(1))
            d2 = "reference" if p == "uniform" else ci((acc(*e, STALE) * 1.0 - acc(*base, STALE))[:, TEST].mean(1))
            say("| %s | %s | %.1f | %s | %s | %s | %s | %s | %s | %s |" % (a, p, gap[p], pc(h), pc(acc(*e, RECENT)), pc(acc(*e, STALE)), pc(h, [0]), pc(h, [7]), d1, d2))

    # C. learning curve on wallets never seen
    rows = unseen_rows(H)
    say("\n## C. Number of training wallets, tested on %d wallets none of these encoders saw (chance top-1 %.2f%%)\n" % (len(rows), 100 / len(rows)))
    say("| Method | Training wallets | Validation top-1 | Test top-1 | Test top-1, recent-weighted |\n|---|---|---|---|---|")
    un = H.ok[rows]; seen = np.setdiff1d(H.ok, un)
    hand = Hand(H, H.grid(H.ok, "train", 4))
    fg, fq = hand.hist(win(H, H.grid(un, "train", 8))), hand.hist(win(H, H.grid(un, "test", 8)))
    ff = hand.hist(win(H, H.grid(seen, "train", 16)))
    w7 = 0.7 ** np.arange(7, -1, -1)
    hh = [top1(*lda(ff, (fg * w[None, :, None]).sum(1) / w.sum(), fq)) for w in (EQUAL, w7)]
    say("| Histograms with a fitted metric (metric fitted on the other %d wallets) | none | %s | %s | %s |" % (len(seen), pc(hh[0], VAL), pc(hh[0]), pc(hh[1])))
    for a in archs:
        for k in SIZES:
            e = load("%s, %d training wallets" % (a, k))
            if e is not None:
                say("| %s | %d | %s | %s | %s |" % (a, k, pc(acc(*e, rows=rows), VAL), pc(acc(*e, rows=rows)), pc(acc(*e, RECENT, rows))))
        e = load("%s, seed 1" % a)
        say("| %s, for comparison: trained on all %d wallets including these | %d | %s | %s | %s |" % (a, len(H.ok), len(H.ok), pc(acc(*e, rows=rows), VAL), pc(acc(*e, rows=rows)), pc(acc(*e, RECENT, rows))))
        e3, e15 = load("%s, 3000 training wallets" % a), load("%s, 1500 training wallets" % a)
        if e3 is not None and e15 is not None:
            say("| %s: 3,000 minus 1,500 training wallets, test (95%% interval) | | | %s | %s |" % (a, ci((acc(*e3, rows=rows) * 1.0 - acc(*e15, rows=rows))[:, TEST].mean(1)),
                                                                                                   ci((acc(*e3, RECENT, rows) * 1.0 - acc(*e15, RECENT, rows))[:, TEST].mean(1))))
    missing = [n for n, _ in CONFIGS if load(n) is None]
    if missing:
        say("\n- Not finished or failed: " + "; ".join(missing))
    if "--test" not in sys.argv:
        open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    os.makedirs("ckpt3", exist_ok=True)
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if sys.argv[1] == "train":
        train([s for s in arg("--only", "").split(";") if s], int(arg("--steps", 0)))
    else:
        report()
