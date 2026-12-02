#!/usr/bin/env python3
"""Two robustness tests of the wallet fingerprint (appends to results.md):

  3. Stronger non-learned baselines on the same re-identification task.
  4. Unseen wallets: an encoder trained on 3,000 wallets, tested on 936 it never saw.

    python3 wallet_types.py train --arch pool --unseen 936 --max-steps 8683   # first
    python3 wallet_tests.py
"""
import numpy as np, torch
import wallet_types as WT
from wallet_dig import embed

Q, G = 8, 8                                # held-out query windows / training-period gallery windows per wallet
CONT = [0, 1, 3, 8, 10]                    # price paid, size, gap, time to resolution, gap within a market
FLAG = [2, 4, 5, 9]                        # buy, same market, reversal, resolution known
out = []


def say(s=""):
    print(s); out.append(s)


def win(H, first):
    return H.F[first[..., None] + np.arange(WT.W)]            # (..., W, NF)


class Hand:
    """Hand-built window descriptors, no learning."""
    def __init__(self, H, ref):
        x = win(H, ref).reshape(-1, WT.NF)
        self.edges = {c: np.quantile(x[:, c], np.linspace(0, 1, 9)[1:-1]) for c in CONT}

    def moments(self, x):
        return np.concatenate([x.mean(-2), x.std(-2)], -1)

    def hist(self, x):
        f = [x[..., FLAG].mean(-2)]
        b = {c: np.searchsorted(self.edges[c], x[..., c]) for c in CONT}          # 8 quantile bins each
        for c in CONT:
            f.append(np.stack([(b[c] == k).mean(-1) for k in range(8)], -1))
        hour = ((np.arctan2(x[..., 6], x[..., 7]) % (2 * np.pi)) / (2 * np.pi) * 6).astype(int).clip(0, 5)
        f.append(np.stack([(hour == k).mean(-1) for k in range(6)], -1))
        j = (b[0] // 2) * 4 + (b[1] // 2)                                         # joint price x size, 4 x 4
        f.append(np.stack([(j == k).mean(-1) for k in range(16)], -1))
        j = (b[1] // 2) * 4 + (b[3] // 2)                                         # joint size x gap, 4 x 4
        f.append(np.stack([(j == k).mean(-1) for k in range(16)], -1))
        return np.sqrt(np.concatenate(f, -1))                                     # sqrt: Hellinger-style


def rank_eval(g, q):
    """g: (n, d) gallery; q: (n, Q, d) queries. Larger dot product = closer."""
    n = len(g)
    h1 = np.zeros((n, q.shape[1]), bool); h10 = h1.copy()
    for k in range(q.shape[1]):
        s = q[:, k] @ g.T
        top = np.argpartition(-s, 10, 1)[:, :10]
        h1[:, k] = s.argmax(1) == np.arange(n)
        h10[:, k] = (top == np.arange(n)[:, None]).any(1)
    return h1, h10


def zscore(g, q):
    mu, sd = g.mean(0), g.std(0) + 1e-6
    g, q = (g - mu) / sd, (q - mu) / sd
    return g / np.linalg.norm(g, axis=1, keepdims=True), q / np.linalg.norm(q, axis=-1, keepdims=True)


def lda(fit_x, g, q):
    """Whiten by the within-wallet covariance (fit_x: wallets x windows x d), then nearest centroid."""
    r = (fit_x - fit_x.mean(1, keepdims=True)).reshape(-1, fit_x.shape[-1])
    Sw = r.T @ r / len(r)
    w, V = np.linalg.eigh(Sw + 1e-3 * np.trace(Sw) / len(Sw) * np.eye(len(Sw)))
    M = V / np.sqrt(w)
    mu = g.mean(0)
    g, q = (g - mu) @ M, (q - mu) @ M
    # Euclidean nearest centroid as a dot-product score
    return np.concatenate([g, -0.5 * (g ** 2).sum(1, keepdims=True)], 1), np.concatenate([q, np.ones(q.shape[:-1] + (1,))], -1)


def load(arch, f):
    ck = torch.load(f, weights_only=False)
    net = WT.Encoder(arch=arch); net.load_state_dict(ck["net"]); net.eval()
    return net


def evaluate(H, wallets, fit_wallets, nets, hand, title, note):
    gtr, gte = H.grid(wallets, "train", G), H.grid(wallets, "test", Q)
    xg, xq = win(H, gtr), win(H, gte)
    xf = win(H, H.grid(fit_wallets, "train", 16))
    rows = []
    for name, fn in [("Window means and spreads (the earlier baseline)", hand.moments), ("Histograms of every input + two joint histograms", hand.hist)]:
        fg, fq, ff = fn(xg), fn(xq), fn(xf)
        rows.append((name, rank_eval(*zscore(fg.mean(1), fq))))
        rows.append((name + ", with a fitted metric (LDA)", rank_eval(*lda(ff, fg.mean(1), fq))))
    for name, net in nets:
        g = embed(net, H, gtr)
        q = np.stack([embed(net, H, gte[:, k:k + 1]) for k in range(Q)], 1)
        rows.append((name, rank_eval(g, q)))
    say("\n## %s" % title)
    say("%s %d wallets, %d queries; chance top-1 %.2f%%.\n" % (note, len(wallets), Q * len(wallets), 100 / len(wallets)))
    say("| Method | Top-1 | Top-10 |\n|---|---|---|")
    for name, (h1, h10) in rows:
        say("| %s | %.1f%% | %.1f%% |" % (name, 100 * h1.mean(), 100 * h10.mean()))
    return dict(rows)


def boot(a, b, rng):
    d = a[0].mean(1) - b[0].mean(1)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return "%+.1f points (95%% interval %+.1f to %+.1f)" % (100 * d.mean(), *(100 * np.percentile(bs, [2.5, 97.5])))


def main():
    H = WT.Hist()
    rng = np.random.default_rng(0)
    hand = Hand(H, H.grid(H.ok, "train", 4))
    pool, gru = load("pool", "ckpt3/encoder_pool.pt"), load("gru", "ckpt3/encoder.pt")
    say("\n# Robustness of the wallet fingerprint")
    r = evaluate(H, H.ok, H.ok, [("Learned embedding, GRU", gru), ("Learned embedding, pooled MLP", pool)], hand,
                 "Test 3: stronger non-learned baselines", "Each held-out 64-order window must find its wallet among")
    best = max((k for k in r if "Learned" not in k), key=lambda k: r[k][0].mean())
    say("\n- Pooled embedding minus the best non-learned method (%s): %s" % (best.lower(), boot(r["Learned embedding, pooled MLP"], r[best], rng)))

    un = WT.unseen_wallets(H)
    seen = np.setdiff1d(H.ok, un)
    pu = load("pool", "ckpt3/encoder_pool_unseen.pt")
    r = evaluate(H, un, seen, [("Pooled encoder that trained on these wallets' early orders", pool),
                               ("Pooled encoder that never saw these wallets", pu)], hand,
                 "Test 4: wallets the encoder never saw", "Gallery and queries are the held-out wallets only:")
    say("\n- Never-saw minus trained-on: %s" % boot(r["Pooled encoder that never saw these wallets"], r["Pooled encoder that trained on these wallets' early orders"], rng))
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
