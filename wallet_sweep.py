#!/usr/bin/env python3
"""Architecture comparison for the wallet encoder: every variant trained for the same number of steps.

    python3 wallet_sweep.py train [--budget 170]   # trains whatever is unfinished (repeat until it says done)
    python3 wallet_sweep.py report                 # table, appended to results.md

    python3 wallet_sweep.py train --long           # the long GPU run: 20,000 steps, widths up to 1,024
    python3 wallet_sweep.py report --long
"""
import os, subprocess, sys, time
import numpy as np, torch

STEPS = 4000
CONFIGS = [("pool", 32, 32), ("pool", 64, 32), ("pool", 128, 32), ("pool", 64, 16), ("pool", 64, 64),
           ("attn", 64, 32), ("attn", 128, 32), ("gru", 64, 32), ("pool", 256, 32)]
TAG = ""
if "--long" in sys.argv:                           # meant for a GPU
    STEPS, TAG = 20000, "_long"
    CONFIGS = [("pool", 64, 32), ("pool", 256, 32), ("pool", 512, 32), ("pool", 1024, 32), ("pool", 512, 64),
               ("attn", 512, 32), ("gru", 64, 32), ("gru", 256, 32)]
path = lambda c: "ckpt3/sweep_%s_h%d_o%d%s.pt" % (c + (TAG,))
done = lambda c: os.path.exists(path(c)) and torch.load(path(c), weights_only=False, map_location="cpu")["step"] >= STEPS


def train(budget):
    t0 = time.time()
    for c in CONFIGS:
        while not done(c):
            left = budget - (time.time() - t0)
            if left < 45:
                print("out of time; run again"); return
            cmd = [sys.executable, "wallet_types.py", "train", "--sweep", "--arch", c[0], "--hid", str(c[1]),
                   "--out", str(c[2]), "--max-steps", str(STEPS), "--seconds", str(left), "--tag", TAG]
            if TAG:                                 # long run: show progress
                print("training", c, flush=True)
                if subprocess.run(cmd).returncode:
                    sys.exit("training failed for %s" % (c,))
            else:
                subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("finished", c, flush=True)
    print("all done")


T0 = time.time()
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9


def report():
    import wallet_types as WT
    from wallet_dig import embed
    from wallet_tests import rank_eval
    H = WT.Hist()
    ok = H.ok
    gtr, gte = H.grid(ok, "train", 8), H.grid(ok, "test", 8)
    rng = np.random.default_rng(0)
    res = {}
    for c in CONFIGS:
        if not done(c):
            continue
        cache = path(c)[:-3] + "_eval.npz"                 # the wide models are slow to evaluate on a CPU
        if os.path.exists(cache):
            z = np.load(cache); res[c] = (z["h1"], z["h10"], int(z["n"])); continue
        net = WT.Encoder(c[1], c[2], c[0]); net.load_state_dict(torch.load(path(c), weights_only=False, map_location="cpu")["net"]); net.eval()
        g, q = [], []
        for b in range(0, len(ok), 250):                   # in blocks, each cached, so a slow CPU can resume
            part = path(c)[:-3] + "_emb%d.npz" % b
            if not os.path.exists(part):
                if time.time() - T0 > BUDGET:
                    sys.exit("out of time; run the report again to continue")
                bs = max(128, 4096 * 64 // c[1])            # wide models need smaller batches to fit in memory
                np.savez(part, g=embed(net, H, gtr[b:b + 250], bs=bs),
                         q=np.stack([embed(net, H, gte[b:b + 250, k:k + 1], bs=bs) for k in range(8)], 1))
            z = np.load(part); g.append(z["g"]); q.append(z["q"])
        g, q = np.concatenate(g), np.concatenate(q)
        res[c] = rank_eval(g, q) + (sum(p.numel() for p in net.parameters()),)
        np.savez(cache, h1=res[c][0], h10=res[c][1], n=res[c][2])
        print("evaluated", c, flush=True)
    ref = ("pool", 64, 32)
    if ref not in res:
        sys.exit("the reference model (pooled, width 64) is not trained yet")
    names = {"pool": "Pooled MLP", "attn": "Attention pooling", "gru": "GRU"}
    out = ["\n# Architecture comparison (every encoder trained for %d steps, same data and loss)\n" % STEPS,
           "- Held-out re-identification among %d wallets, 8 windows per wallet" % len(ok),
           "\n| Encoder | Hidden size | Embedding size | Parameters | Top-1 | Top-10 | Top-1 vs reference (95% interval) |", "|---|---|---|---|---|---|---|"]
    for c, (h1, h10, n) in res.items():
        if c == ref:
            diff = "reference"
        else:
            d = h1.mean(1) - res[ref][0].mean(1)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            diff = "%+.1f (%+.1f to %+.1f)" % (100 * d.mean(), *(100 * np.percentile(bs, [2.5, 97.5])))
        out.append("| %s | %d | %d | %d | %.1f%% | %.1f%% | %s |" % (names[c[0]], c[1], c[2], n, 100 * h1.mean(), 100 * h10.mean(), diff))
    print("\n".join(out))
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9)
    else:
        report()
