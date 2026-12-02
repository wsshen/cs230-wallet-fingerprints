#!/usr/bin/env python3
"""Does event order matter? Compares the GRU encoder with the order-blind pooled encoder
(same data, loss and number of training steps). Appends to results.md.

    python3 wallet_types.py train --arch pool --max-steps 8683    # train the pooled encoder first
    python3 wallet_arch.py
"""
import numpy as np, torch
import wallet_types as WT
from wallet_dig import embed

Q = 8                                                   # held-out query windows per wallet


def main():
    H = WT.Hist()
    ok = H.ok
    gtr, gte = H.grid(ok, "train", 8), H.grid(ok, "test", Q)
    rng = np.random.default_rng(0)
    shuffle = lambda x: np.take_along_axis(x, rng.random(x.shape[:2]).argsort(1)[..., None], 1)
    hits, info = {}, {}
    for arch, f in [("gru", "ckpt3/encoder.pt"), ("pool", "ckpt3/encoder_pool.pt")]:
        ck = torch.load(f, weights_only=False)
        net = WT.Encoder(arch=arch); net.load_state_dict(ck["net"]); net.eval()
        info[arch] = (ck["step"], sum(p.numel() for p in net.parameters()), ck["log"])
        for tag, fn in [("", None), ("_shuffled", shuffle)]:
            g = embed(net, H, gtr, fn)
            h1, h10 = np.zeros((len(ok), Q), bool), np.zeros((len(ok), Q), bool)
            for q in range(Q):                          # every held-out window is its own query
                rank = (-(embed(net, H, gte[:, q:q + 1], fn) @ g.T)).argsort(1)[:, :10]
                h1[:, q] = rank[:, 0] == np.arange(len(ok))
                h10[:, q] = (rank == np.arange(len(ok))[:, None]).any(1)
            hits[arch + tag] = (h1, h10)
    out = ["\n# Does the order of events matter? GRU against an order-blind encoder\n",
           "- Both trained with the same data and loss for %d steps; %d held-out windows per wallet, %d queries in total"
           % (info["gru"][0], Q, Q * len(ok)),
           "\n| Encoder | Parameters | Top-1 | Top-10 | Top-1 with events shuffled |", "|---|---|---|---|---|"]
    for arch, name in [("gru", "GRU (reads events in order)"), ("pool", "Pooled MLP (order-blind)")]:
        out.append("| %s | %d | %.1f%% | %.1f%% | %.1f%% |" % (name, info[arch][1], 100 * hits[arch][0].mean(),
                                                             100 * hits[arch][1].mean(), 100 * hits[arch + "_shuffled"][0].mean()))
    d = hits["pool"][0].mean(1) - hits["gru"][0].mean(1)   # per-wallet difference, resampled over wallets
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    out.append("\n- Pooled minus GRU, top-1: %+.1f points (95%% interval %+.1f to %+.1f, resampling wallets)"
               % (100 * d.mean(), *(100 * np.percentile(bs, [2.5, 97.5]))))
    out.append("- Top-1 during training (single query per wallet), step: GRU / pooled: " + ", ".join(
        "%d: %.1f%% / %.1f%%" % (a[0], 100 * a[2], 100 * b[2]) for a, b in zip(info["gru"][2], info["pool"][2])))
    print("\n".join(out))
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
