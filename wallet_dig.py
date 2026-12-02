#!/usr/bin/env python3
"""Two follow-ups on the wallet embedding (appends to results.md):

  A. What is the fingerprint made of?  Re-identification after removing one input group, with
     only one group left, and with the order of events inside each window shuffled.
  B. Linked wallets.  Pairs of different wallets that the encoder cannot tell apart, checked
     against evidence the encoder never saw: which markets they trade and when.

    python3 wallet_dig.py
"""
import numpy as np, pandas as pd, torch, torch.nn.functional as Fn
import wallet_types as WT

GROUPS = {"price paid": [0], "order size": [1], "buy or sell": [2], "time gaps": [3, 10],
          "market switching": [4, 5], "hour of day": [6, 7], "time to resolution": [8, 9]}
out = []


def say(s=""):
    print(s); out.append(s)


@torch.no_grad()
def embed(net, H, first, fn=None, bs=4096):
    flat = first.reshape(-1)
    zs = []
    for i in range(0, len(flat), bs):
        x = H.F[flat[i:i + bs, None] + np.arange(WT.W)[None, :]]
        zs.append(net(torch.from_numpy(x if fn is None else fn(x))))
    z = torch.cat(zs).reshape(first.shape[0], first.shape[1], -1).mean(1)
    return Fn.normalize(z, dim=1).numpy()


def ablation(net, H, gtr, gq):
    mean = H.F[H.start[H.ok][:, None] + np.arange(WT.W)].reshape(-1, WT.NF).mean(0)
    rng = np.random.default_rng(0)

    def drop(cols):
        def f(x):
            x = x.copy(); x[..., cols] = mean[cols]; return x
        return f

    def keep(cols):
        other = [c for c in range(WT.NF) if c not in cols]
        return drop(other)

    def shuffle(x):
        return np.take_along_axis(x, rng.random(x.shape[:2]).argsort(1)[..., None], 1)
    run = lambda fn: WT.reid(embed(net, H, gtr, fn), embed(net, H, gq, fn))
    base = run(None)
    say("\n## What is the fingerprint made of?")
    say("Re-identification of one held-out window among %d wallets, with inputs altered at test time (no retraining).\n" % len(H.ok))
    say("| Inputs given to the encoder | Top-1 | Top-10 |\n|---|---|---|")
    say("| Everything | %.1f%% | %.1f%% |" % (100 * base[0], 100 * base[1]))
    r = run(shuffle)
    say("| Everything, order of the 64 events shuffled | %.1f%% | %.1f%% |" % (100 * r[0], 100 * r[1]))
    res = {g: (run(drop(c)), run(keep(c))) for g, c in GROUPS.items()}
    for g, (d, k) in sorted(res.items(), key=lambda kv: kv[1][0][0]):
        say("| Without %s | %.1f%% | %.1f%% |" % (g, 100 * d[0], 100 * d[1]))
    for g, (d, k) in sorted(res.items(), key=lambda kv: -kv[1][1][0]):
        say("| Only %s | %.1f%% | %.1f%% |" % (g, 100 * k[0], 100 * k[1]))


def linking(H, ztr, zte):
    ok = H.ok
    n = len(ok)
    z = ztr + zte
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    self_sim = (ztr * zte).sum(1)                              # same wallet, early vs late
    S = z @ z.T
    np.fill_diagonal(S, -1)
    nn = S.argmax(1)
    cross = np.minimum((ztr * zte[nn]).sum(1), (zte * ztr[nn]).sum(1))   # early-vs-late similarity ACROSS the pair
    mutual = nn[nn] == np.arange(n)
    # a pair is a candidate if each is the other's nearest neighbour and, across time, they look
    # as alike as a typical wallet looks like itself
    tau = np.median(self_sim)
    cand = np.flatnonzero(mutual & (np.arange(n) < nn) & (cross >= tau))
    pairs = [(i, nn[i]) for i in cand]
    rng = np.random.default_rng(0)
    rand = [(i, j) for i, j in rng.integers(0, n, (3000, 2)) if i != j][:2000]
    near = [(i, nn[i]) for i in np.flatnonzero(mutual & (np.arange(n) < nn) & (cross < tau))]

    def sets(i):
        a, b = H.start[ok[i]], H.start[ok[i]] + H.n[ok[i]]
        cid, ts = H.cid[a:b].astype("int64"), H.ts[a:b]
        return np.unique(cid), np.unique(cid * 2**26 + (ts // 60 - 26000000)), ts.min(), ts.max(), np.unique(ts // 86400)

    cache = {}

    def ev(i, j):
        for k in (i, j):
            if k not in cache:
                cache[k] = sets(k)
        (ci, ki, a0, a1, di), (cj, kj, b0, b1, dj) = cache[i], cache[j]
        inter = len(np.intersect1d(ci, cj, assume_unique=True))
        sync = len(np.intersect1d(ki, kj, assume_unique=True))
        return {"market_jaccard": inter / (len(ci) + len(cj) - inter),
                "same_minute_share": sync / min(len(ki), len(kj)),          # same market, same minute
                "active_days_jaccard": len(np.intersect1d(di, dj)) / len(np.union1d(di, dj)),
                "disjoint_in_time": float(a1 < b0 or b1 < a0)}

    say("\n## Linked wallets")
    say("- Same wallet, early vs late orders: median similarity %.3f. Two different wallets: median %.3f, 99.9th percentile %.3f"
        % (tau, np.median(S[S > -1]), np.quantile(S[np.triu_indices(n, 1)], 0.999)))
    say("- Candidate pairs: each is the other's nearest neighbour, and across time they are as similar as a typical wallet is to itself: **%d pairs** (%d wallets of %d)"
        % (len(pairs), 2 * len(pairs), n))
    say("\nEvidence the encoder never saw (it has no market identities and no dates):\n")
    say("| Pairs | Number | Median share of markets in common | Median share of trades in the same market and minute | Pairs with >10% same-minute trades | Median overlap of active days |\n|---|---|---|---|---|---|")
    rows = {}
    for name, ps in [("Candidate linked pairs", pairs), ("Mutual nearest neighbours below the threshold", near), ("Random pairs", rand)]:
        d = pd.DataFrame([ev(i, j) for i, j in ps])
        rows[name] = d
        say("| %s | %d | %.3f | %.3f | %.0f%% | %.2f |" % (name, len(d), d.market_jaccard.median(), d.same_minute_share.median(),
                                                         100 * (d.same_minute_share > 0.10).mean(), d.active_days_jaccard.median()))
    d = rows["Candidate linked pairs"]
    addr = pd.read_csv("wallets.csv").wallet.values[ok]
    d.insert(0, "wallet_a", addr[[i for i, _ in pairs]]); d.insert(1, "wallet_b", addr[[j for _, j in pairs]])
    d.insert(2, "similarity", [S[i, j] for i, j in pairs])
    d.sort_values("same_minute_share", ascending=False).to_csv("linked_pairs.csv", index=False)
    strong = d[(d.same_minute_share > 0.10) & (d.market_jaccard > 0.10)]
    say("\n- Candidate pairs that also trade the same markets in the same minutes (>10%% of trades and >10%% of markets): %d" % len(strong))
    say("- Candidate pairs never active at the same time (one stops before the other starts): %d" % int(d.disjoint_in_time.sum()))
    r = rows["Random pairs"]
    say("- Random pairs meeting the same two thresholds: %d of %d" % (((r.same_minute_share > 0.10) & (r.market_jaccard > 0.10)).sum(), len(r)))


def main():
    H = WT.Hist()
    net = WT.Encoder()
    ck = torch.load("ckpt3/encoder.pt", weights_only=False)
    net.load_state_dict(ck["net"]); net.eval()
    gtr, gte = H.grid(H.ok, "train", 8), H.grid(H.ok, "test", 8)
    say("\n# Wallet embedding: deeper tests (encoder at step %d)" % ck["step"])
    ablation(net, H, gtr, gte[:, :1])
    linking(H, embed(net, H, gtr), embed(net, H, gte))
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
