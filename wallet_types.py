#!/usr/bin/env python3
"""Wallet encoder: self-supervised (contrastive) embedding of trading behaviour.

    python3 wallet_types.py train --max-steps 20000 # contrastive training (resumes from ckpt3/)
                                                    # uses the Apple GPU (MPS) or CUDA when available

Training signal: two different 64-order windows from the same wallet should get similar
embeddings; windows from other wallets should not (InfoNCE). The inputs describe behaviour only
(price paid, size, timing, market switching, time to resolution) - never whether the bet won.
Each wallet's first 70% of orders is used for training; the last 30% is held out.
"""
import argparse, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn

W, NF, MIN_ORDERS = 64, 11, 256
FEATS = ["price_paid", "log_size", "is_buy", "log_gap", "same_market", "reversal", "hour_sin", "hour_cos",
         "log_horizon", "horizon_known", "log_gap_market"]


class Hist:
    def __init__(self, path="hist_cache.npz", d=None):
        d = np.load(path) if d is None else d          # d: arrays already sorted by wallet then time
        self.w, self.ts, self.cid = d["w"], d["ts"], d["cid"]
        self.edge, self.mo, self.c, self.lsize, self.dir = d["edge"], d["mo"], d["c"], d["lsize"], d["dir"]
        n = len(self.w)
        F = np.empty((n, NF), "float32")
        res_all, buy = d["res"], d["buy"]
        for a in range(0, n, 2_000_000):               # in chunks, to keep peak memory low
            b = min(n, a + 2_000_000)
            i = np.arange(a, b); p = np.maximum(i - 1, 0)
            prev_same_w = (i > 0) & (self.w[i] == self.w[p])
            gap = np.where(prev_same_w, self.ts[i] - self.ts[p], 0)
            same = prev_same_w & (self.cid[i] == self.cid[p])
            rev = same & (self.dir[i] != self.dir[p])
            hour = (self.ts[a:b] % 86400) / 86400 * 2 * np.pi
            res = res_all[a:b].astype("int64")
            known = res < 2**31 - 1
            hor = np.where(known, np.clip(res - self.ts[a:b], 0, None), 0)
            F[a:b, 0], F[a:b, 1], F[a:b, 2] = self.c[a:b], self.lsize[a:b] / 3, buy[a:b]
            F[a:b, 3], F[a:b, 4], F[a:b, 5] = np.log1p(gap) / 10, same, rev
            F[a:b, 6], F[a:b, 7] = np.sin(hour), np.cos(hour)
            F[a:b, 8], F[a:b, 9] = np.log1p(hor) / 15, known
            F[a:b, 10] = np.where(same, np.log1p(gap) / 10, 0)
        self.F = F
        nw = int(self.w.max()) + 1
        self.start = np.searchsorted(self.w, np.arange(nw))
        self.n = np.diff(np.r_[self.start, n])
        self.split = self.start + (0.7 * self.n).astype(int)        # first held-out order of each wallet
        self.ok = np.flatnonzero(self.n >= MIN_ORDERS)

    def windows(self, first):
        return torch.from_numpy(self.F[first[:, None] + np.arange(W)[None, :]])

    def pair(self, wallets, rng):
        """Two non-overlapping training windows per wallet."""
        m = self.split[wallets] - self.start[wallets]               # training orders available
        a = (rng.random(len(wallets)) * (m - 2 * W + 1)).astype(int)
        b = a + W + (rng.random(len(wallets)) * (m - 2 * W - a + 1)).astype(int)
        return self.windows(self.start[wallets] + a), self.windows(self.start[wallets] + b)

    def grid(self, wallets, part, k):
        """k evenly spaced windows per wallet from the training part or the held-out part."""
        lo = self.start[wallets] if part == "train" else self.split[wallets]
        hi = (self.split[wallets] if part == "train" else self.start[wallets] + self.n[wallets]) - W
        return (lo[:, None] + (np.linspace(0, 1, k)[None, :] * (hi - lo)[:, None]).astype(int))


class Encoder(nn.Module):
    """arch="gru": a GRU reads the 64 events in order.
    arch="pool": every event is encoded on its own and the results are pooled, so order cannot matter.
    arch="attn": like "pool", but a learned attention weight decides how much each event counts."""
    def __init__(self, hid=64, out=32, arch="gru"):
        super().__init__()
        self.arch = arch
        self.emb = nn.Sequential(nn.Linear(NF, hid), nn.ReLU())
        if arch == "gru":
            self.gru = nn.GRU(hid, hid, batch_first=True)
        else:
            self.mlp = nn.Sequential(nn.Linear(hid, 2 * hid), nn.ReLU(), nn.Linear(2 * hid, hid), nn.ReLU())
            if arch == "attn":
                self.score = nn.Linear(hid, 1)
        self.proj = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Linear(hid, out))

    def forward(self, x):
        if self.arch == "gru":
            o = self.gru(self.emb(x))[0]
            pooled = torch.cat([o.mean(1), o[:, -1]], 1)
        else:
            o = self.mlp(self.emb(x))
            avg = (torch.softmax(self.score(o), 1) * o).sum(1) if self.arch == "attn" else o.mean(1)
            pooled = torch.cat([avg, o.max(1)[0]], 1)
        return Fn.normalize(self.proj(pooled), dim=1)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")                 # Apple-silicon GPU
    return torch.device("cpu")


def move(obj, dev):
    """Move every tensor inside a nested dict/list (e.g. an optimizer state) to a device."""
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, dict):
        return {k: move(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(move(v, dev) for v in obj)
    return obj


@torch.no_grad()
def embed(net, H, first, bs=4096):
    """Mean embedding over each row of window start positions -> one vector per wallet."""
    dev = next(net.parameters()).device
    net.eval()
    flat = first.reshape(-1)
    z = torch.cat([net(H.windows(flat[i:i + bs]).to(dev)) for i in range(0, len(flat), bs)])
    net.train()
    return Fn.normalize(z.reshape(first.shape[0], first.shape[1], -1).mean(1), dim=1).cpu().numpy()


def reid(gallery, query):
    """Share of held-out windows whose nearest (and 10 nearest) wallet is the right one."""
    rank = (-(query @ gallery.T)).argsort(1)
    hit = rank == np.arange(len(query))[:, None]
    return hit[:, 0].mean(), hit[:, :10].any(1).mean()


def unseen_wallets(H, k=936):
    """A fixed random set of wallets that the --unseen encoder never trains on."""
    return np.sort(np.random.default_rng(7).permutation(H.ok)[:k])


def train(a):
    t0 = time.time()
    torch.manual_seed(230)
    dev = pick_device(a.device)
    H = Hist()
    net = Encoder(a.hid, a.out, a.arch).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    os.makedirs("ckpt3", exist_ok=True)
    path, step, log = "ckpt3/encoder%s%s.pt" % ("" if a.arch == "gru" else "_" + a.arch, "_unseen" if a.unseen else ""), 0, []
    if a.sweep:                                    # separate checkpoints for the architecture comparison
        path = "ckpt3/sweep_%s_h%d_o%d%s.pt" % (a.arch, a.hid, a.out, a.tag)
    if os.path.exists(path) and not a.fresh:
        ck = torch.load(path, weights_only=False, map_location="cpu")
        net.load_state_dict(ck["net"]); opt.load_state_dict(move(ck["opt"], dev)); step, log = ck["step"], ck["log"]
    pool = H.ok
    if a.unseen:                                   # keep some wallets completely out of training
        pool = np.setdiff1d(H.ok, unseen_wallets(H, a.unseen))
    print("%d wallets with >=%d orders, training on %d; device %s; resume step %d"
          % (len(H.ok), MIN_ORDERS, len(pool), dev, step), flush=True)
    rng = np.random.default_rng(230 + step)
    run, n = torch.zeros((), device=dev), 0

    def checkpoint():
        """Held-out re-identification, then save (always as CPU tensors so any machine can load it)."""
        nonlocal run, n
        g = embed(net, H, H.grid(H.ok, "train", 8))
        q = embed(net, H, H.grid(H.ok, "test", 1))
        log.append((step, float(run) / max(n, 1)) + reid(g, q))
        run, n = torch.zeros((), device=dev), 0
        torch.save({"net": move(net.state_dict(), "cpu"), "opt": move(opt.state_dict(), "cpu"), "step": step,
                    "log": log, "cfg": (a.hid, a.out, a.arch)}, path)
        print("step %5d  loss %.3f  held-out re-identification top-1 %.3f  top-10 %.3f  (%.0fs)"
              % (log[-1] + (time.time() - t0,)), flush=True)

    last = step
    while time.time() - t0 < a.seconds - 25 and step < a.max_steps:
        wl = rng.choice(pool, a.bs, replace=False)
        xa, xb = H.pair(wl, rng)
        za, zb = net(xa.to(dev)), net(xb.to(dev))
        logits = za @ zb.T / a.temp
        y = torch.arange(len(wl), device=dev)
        loss = (Fn.cross_entropy(logits, y) + Fn.cross_entropy(logits.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1; run += loss.detach(); n += 1
        if step % a.eval_every == 0:
            checkpoint(); last = step
    if step != last or not log:
        checkpoint()
    print("%s: %d parameters; chance top-1 %.4f; %.0fs this run" % (a.arch, sum(p.numel() for p in net.parameters()), 1 / len(H.ok), time.time() - t0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--seconds", type=float, default=1e9, help="stop after this much time (default: no limit)")
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--arch", default="gru", choices=["gru", "pool", "attn"])
    ap.add_argument("--hid", type=int, default=64)
    ap.add_argument("--out", type=int, default=32)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the sweep checkpoint name")
    ap.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    ap.add_argument("--eval-every", type=int, default=1000, help="test and save every this many steps")
    ap.add_argument("--max-steps", type=int, default=10**9)
    ap.add_argument("--unseen", type=int, default=0, help="hold this many wallets out of training entirely")
    a = ap.parse_args()
    train(a)
