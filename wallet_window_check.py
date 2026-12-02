#!/usr/bin/env python3
"""Is the gain from longer windows just "more orders"? (no training; appends to results.md)

    python3 wallet_window_check.py [--budget N]     # resumable

The round-3 sweep trained the attention encoder with windows of 64, 128 and 256 orders. Here the 64-order encoder
is given exactly the same orders as the longer models: each 128- or 256-order window (queries and references alike)
is cut into consecutive 64-order pieces and the piece embeddings are averaged.
Same 3,638 wallets, same held-out windows, same validation / test split as the round-3 table.
"""
import os, sys, time
import numpy as np, torch
import wallet_types as WT
import wallet_sweep2 as S2

T0 = time.time()
BUDGET = float(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 1e9
VAL, TEST = S2.VAL, S2.TEST


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def top1(g, q):
    return np.stack([(q[:, k] @ g.T).argmax(1) == np.arange(len(g)) for k in range(q.shape[1])], 1)


def grid(H, ok, part, L):                       # Hist.grid for windows of L orders
    lo = H.start[ok] if part == "train" else H.split[ok]
    hi = (H.split[ok] if part == "train" else H.start[ok] + H.n[ok]) - L
    return lo[:, None] + (np.linspace(0, 1, 8)[None, :] * (hi - lo)[:, None]).astype(int)


def main():
    H = WT.Hist(); ok = H.ok[H.n[H.ok] >= S2.MIN_R3]
    ck = torch.load("ckpt3/s4_window_64.pt", weights_only=False, map_location="cpu")
    net = S2.Encoder2(nf=WT.NF, **ck["cfg"]); net.load_state_dict(ck["best_state"]); net.eval()
    WT.W = 64
    emb = {}
    for L in (64, 128, 256):
        for part in ("train", "test"):
            first = grid(H, ok, part, L)
            for j in range(L // 64):            # j-th 64-order piece of every window
                p = "ckpt3/wchk_%d_%s_%d.npy" % (L, part, j)
                if not os.path.exists(p):
                    if time.time() - T0 > BUDGET:
                        sys.exit("out of time; run again to continue")
                    with torch.no_grad():
                        np.save(p, np.stack([WT.embed(net, H, first[:, k:k + 1] + 64 * j, 1024) for k in range(8)], 1))
                    print("  embedded L=%d %s piece %d (%.0fs)" % (L, part, j, time.time() - T0), flush=True)
                emb[L, part, j] = np.load(p)
    rng = np.random.default_rng(0)

    def ci(d):
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return "%+.1f (%+.1f to %+.1f)" % (100 * d.mean(), 100 * np.quantile(b, .025), 100 * np.quantile(b, .975))

    out = ["\n# Is the gain from longer windows just more orders? (attention encoder, %d wallets with at least %d orders)\n" % (len(ok), S2.MIN_R3),
           "The 64-order encoder is given the same orders as the longer models, cut into consecutive 64-order pieces whose embeddings are averaged (queries and references alike). Test = last 5 held-out windows.\n",
           "| Orders per query | Encoder trained on windows of that length | 64-order encoder, pieces averaged | Difference, test (95% interval) | Validation: trained / averaged |", "|---|---|---|---|---|"]
    for L in (64, 128, 256):
        tr = np.stack([emb[L, "train", j] for j in range(L // 64)], 2)      # wallets x 8 x pieces x d
        te = np.stack([emb[L, "test", j] for j in range(L // 64)], 2)
        h = top1(nrm(tr.mean((1, 2))), nrm(te.mean(2)))
        z = np.load("ckpt3/s4_window_%d_eval.npz" % L)["h1"]
        out.append("| %d | %.1f%% | %.1f%% | %s | %.1f%% / %.1f%% |" % (L, 100 * z[:, TEST].mean(), 100 * h[:, TEST].mean(),
                   "same model" if L == 64 else ci((z * 1.0 - h)[:, TEST].mean(1)), 100 * z[:, VAL].mean(), 100 * h[:, VAL].mean()))
    print("\n".join(out))
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
