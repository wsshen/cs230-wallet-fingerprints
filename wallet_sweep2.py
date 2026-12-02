#!/usr/bin/env python3
"""Second architecture sweep for the wallet encoder: regularisation, depth, normalisation,
attention between orders, pooling statistics, batch size, temperature and learning-rate schedule.

    python3 wallet_sweep2.py train            # trains every unfinished model (resumable; uses the GPU)
    python3 wallet_sweep2.py report           # table, appended to results.md

    python3 wallet_sweep2.py train --round2   # follow-up: lower temperatures, combinations, longer training
    python3 wallet_sweep2.py report --round2
    python3 wallet_sweep2.py train --round2 --unseen   # the final model again, never shown 936 held-out wallets

    python3 wallet_sweep2.py train --round3   # window length and market category as an input (final configuration)
    python3 wallet_sweep2.py report --round3

Every model is order-blind and trained for the same number of steps. Unlike the first sweep,
the weights that score best on a VALIDATION slice are kept: validation uses the first three of the
eight held-out windows per wallet (the earliest held-out orders); the last five are the test.
"""
import os, sys, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as Fn
import wallet_types as WT

STEPS, EVAL_EVERY = 15000, 1000
BASE = dict(hid=256, out=32, depth=1, norm=False, drop=0.0, wd=1e-4, bs=512, temp=0.1, sched=False, std=False, sab=0)
CONFIGS = [                                   # name, changes from BASE (cheap ones first)
    ("base", {}),
    ("cosine schedule", dict(sched=True)),
    ("dropout 0.1", dict(drop=0.1)),
    ("dropout 0.3", dict(drop=0.3)),
    ("weight decay 0.01", dict(wd=1e-2)),
    ("layer norm", dict(norm=True)),
    ("layer norm, depth 2", dict(norm=True, depth=2)),
    ("layer norm, depth 3", dict(norm=True, depth=3)),
    ("pooling adds spread", dict(std=True)),
    ("temperature 0.05", dict(temp=0.05)),
    ("temperature 0.2", dict(temp=0.2)),
    ("attention between orders x1", dict(norm=True, sab=1)),
    ("attention between orders x2", dict(norm=True, sab=2)),
    ("batch 1024", dict(bs=1024)),
    ("width 512, dropout 0.2, cosine", dict(hid=512, drop=0.2, sched=True)),
    ("batch 2048", dict(bs=2048)),
    ("width 1024, dropout 0.3, cosine", dict(hid=1024, drop=0.3, sched=True)),
]
VAL, TEST = [0, 1, 2], [3, 4, 5, 6, 7]         # held-out window indices
ROUND2 = "--round2" in sys.argv
REF = "base"                                   # the row every other model is compared with
if ROUND2:                                     # round 1 found temperature 0.05 best, and still improving
    REF = "round 1: temperature 0.05"
    BEST = dict(norm=True, sched=True, sab=2)
    CONFIGS = [
        ("temperature 0.03", dict(temp=0.03)),
        ("temperature 0.02", dict(temp=0.02)),
        ("temperature 0.01", dict(temp=0.01)),
        ("temperature 0.05, layer norm, cosine", dict(temp=0.05, norm=True, sched=True)),
        ("temperature 0.05, 40,000 steps, cosine", dict(temp=0.05, sched=True, steps=40000)),
        ("temperature 0.05, attention x2, layer norm, cosine", dict(BEST, temp=0.05)),
        ("temperature 0.03, attention x2, layer norm, cosine", dict(BEST, temp=0.03)),
        ("temperature 0.05, attention x2, layer norm, cosine, 40,000 steps", dict(BEST, temp=0.05, steps=40000)),
    ]
    if "--unseen" in sys.argv:                 # the model chosen on validation, trained without the held-out wallets
        CONFIGS = [("final model, 936 wallets never seen", dict(BEST, temp=0.05, steps=40000, unseen=936))]
ROUND3 = "--round3" in sys.argv
MIN_R3 = 900                                   # round 3 uses wallets long enough for 256-order windows
if ROUND3:                                     # final configuration; vary window length and add market category
    REF = "window 64"
    FINAL = dict(norm=True, sched=True, sab=2, temp=0.05)
    CONFIGS = [("window 16", dict(FINAL, win=16)), ("window 32", dict(FINAL, win=32)), ("window 64", dict(FINAL, win=64)),
               ("window 64 + market category", dict(FINAL, win=64, cat=True)), ("window 128", dict(FINAL, win=128)),
               ("window 128 + market category", dict(FINAL, win=128, cat=True)), ("window 256", dict(FINAL, win=256))]
PREFIX = "ckpt3/s%d%s_" % (4 if ROUND3 else 3 if ROUND2 else 2, "test" if "--test" in sys.argv else "")   # --test: dry run
fname = lambda name: PREFIX + "".join(ch if ch.isalnum() else "_" for ch in name)


class Block(nn.Module):
    """Residual per-order block: (norm) -> Linear -> ReLU -> Linear -> dropout, added to its input."""
    def __init__(self, h, norm, drop):
        super().__init__()
        self.norm = nn.LayerNorm(h) if norm else nn.Identity()
        self.f = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, h), nn.Dropout(drop))

    def forward(self, x):
        return x + self.f(self.norm(x))


class SAB(nn.Module):
    """Self-attention between the orders of a window. No positions are given, so it stays order-blind."""
    def __init__(self, h, drop):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.att = nn.MultiheadAttention(h, 4, dropout=drop, batch_first=True)
        self.f = nn.Sequential(nn.Linear(h, 2 * h), nn.ReLU(), nn.Linear(2 * h, h), nn.Dropout(drop))

    def forward(self, x):
        y = self.n1(x)
        x = x + self.att(y, y, y, need_weights=False)[0]
        return x + self.f(self.n2(x))


class Encoder2(nn.Module):
    def __init__(self, hid=256, out=32, depth=1, norm=False, drop=0.0, std=False, sab=0, nf=None, **_):
        super().__init__()
        self.std = std
        self.emb = nn.Sequential(nn.Linear(nf or WT.NF, hid), nn.ReLU())
        self.blocks = nn.Sequential(*[Block(hid, norm, drop) for _ in range(depth)],
                                    *[SAB(hid, drop) for _ in range(sab)])
        self.last = nn.LayerNorm(hid) if norm else nn.Identity()
        self.proj = nn.Sequential(nn.Linear((3 if std else 2) * hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, out))

    def forward(self, x):
        o = self.last(self.blocks(self.emb(x)))
        parts = [o.mean(1), o.max(1)[0]] + ([o.std(1)] if self.std else [])
        return Fn.normalize(self.proj(torch.cat(parts, 1)), dim=1)


def hits(net, H, bs=2048):
    """(wallets x 8) top-1 and top-10 hit matrices for the eight held-out windows of every wallet."""
    ok = H.ok
    dev = next(net.parameters()).device
    g = torch.from_numpy(WT.embed(net, H, H.grid(ok, "train", 8), bs)).to(dev)
    gte = H.grid(ok, "test", 8)
    target = torch.arange(len(ok), device=dev)[:, None]
    h1, h10 = [], []
    for k in range(8):
        q = torch.from_numpy(WT.embed(net, H, gte[:, k:k + 1], bs)).to(dev)
        top = (q @ g.T).topk(10, dim=1).indices
        h1.append((top[:, :1] == target).any(1).cpu().numpy()); h10.append((top == target).any(1).cpu().numpy())
    return np.stack(h1, 1), np.stack(h10, 1)


def train_one(name, cfg, H, dev, steps):
    steps = steps or cfg.get("steps", STEPS)
    path = fname(name) + ".pt"
    WT.W = cfg.get("win", 64)                  # window length used by sampling, grids and embedding
    H.F = H.F_cat if cfg.get("cat") else H.F_base
    net = Encoder2(nf=H.F.shape[1], **cfg).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=cfg["wd"])
    step, log, best, best_state = 0, [], -1.0, None
    if os.path.exists(path):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        if ck["step"] >= steps and os.path.exists(fname(name) + "_eval.npz"):
            return
        net.load_state_dict(ck["net"]); opt.load_state_dict(WT.move(ck["opt"], dev))
        step, log, best, best_state = ck["step"], ck["log"], ck["best"], ck["best_state"]
    n_par = sum(p.numel() for p in net.parameters())
    print("== %s: %d parameters, device %s, resume step %d" % (name, n_par, dev, step), flush=True)
    rng = np.random.default_rng(230 + step)
    pool = np.setdiff1d(H.ok, WT.unseen_wallets(H, cfg["unseen"])) if cfg.get("unseen") else H.ok
    eval_bs = max(32, 4096 * 64 // cfg["hid"] * 64 // WT.W)
    run, n, t0 = torch.zeros((), device=dev), 0, time.time()
    while step < steps:
        if cfg["sched"]:                         # 500 steps of warm-up, then cosine decay to 5% of the peak
            lr = 1e-3 * min(1, (step + 1) / 500) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / steps)))
            for gp in opt.param_groups:
                gp["lr"] = lr
        wl = rng.choice(pool, cfg["bs"], replace=False)
        xa, xb = H.pair(wl, rng)
        za, zb = net(xa.to(dev)), net(xb.to(dev))
        logits = za @ zb.T / cfg["temp"]
        y = torch.arange(len(wl), device=dev)
        loss = (Fn.cross_entropy(logits, y) + Fn.cross_entropy(logits.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        step += 1; run += loss.detach(); n += 1
        if step % EVAL_EVERY == 0 or step == steps:
            h1, _ = hits(net, H, eval_bs)
            val = float(h1[:, VAL].mean())
            log.append((step, float(run) / n, val, float(h1[:, TEST].mean())))
            run, n = torch.zeros((), device=dev), 0
            if val > best:                       # keep the weights that do best on the validation windows
                best, best_state = val, WT.move(net.state_dict(), "cpu")
            torch.save({"net": WT.move(net.state_dict(), "cpu"), "opt": WT.move(opt.state_dict(), "cpu"), "step": step,
                        "log": log, "best": best, "best_state": best_state, "cfg": cfg, "params": n_par}, path)
            print("   step %5d  loss %.3f  validation top-1 %.3f  (%.0fs)" % (step, log[-1][1], val, time.time() - t0), flush=True)
    net.load_state_dict(best_state)
    h1, h10 = hits(net, H, eval_bs)
    np.savez(fname(name) + "_eval.npz", h1=h1, h10=h10, params=n_par,
             best_step=max(log, key=lambda l: l[2])[0], last_test=log[-1][3])


def load_hist():
    H = WT.Hist()
    H.F_base = H.F
    if ROUND3:
        H.ok = H.ok[H.n[H.ok] >= MIN_R3]
        if any(c.get("cat") for _, c in CONFIGS):    # one-hot market category appended to every order
            z = np.load("market_category.npz")
            k = len(z["names"])
            F = np.zeros((len(H.F), WT.NF + k), "float32")       # one array; the base inputs are a view of it
            F[:, :WT.NF] = H.F
            H.F = None
            for a in range(0, len(F), 2_000_000):
                c = z["cat"][H.cid[a:a + 2_000_000]]
                F[a + np.arange(len(c)), WT.NF + c] = 1
            H.F_cat, H.F_base = F, F[:, :WT.NF]
    return H


def train(only, steps):
    dev = WT.pick_device()
    H = load_hist()
    for name, ch in CONFIGS:
        if only and name not in only:
            continue
        try:
            train_one(name, dict(BASE, **ch), H, dev, steps)
        except Exception as e:                   # e.g. an operation the Apple GPU does not support
            print("!! %s failed: %s: %s" % (name, type(e).__name__, e), flush=True)
    print("sweep finished")


def report():
    H = WT.Hist()
    if ROUND3:
        H.ok = H.ok[H.n[H.ok] >= MIN_R3]
    rng = np.random.default_rng(0)
    res = {}
    for name, _ in CONFIGS:
        if os.path.exists(fname(name) + "_eval.npz"):
            res[name] = np.load(fname(name) + "_eval.npz")
    if ROUND2:                                   # compare with round 1's best and its base
        r1 = lambda n: "ckpt3/s2_" + "".join(ch if ch.isalnum() else "_" for ch in n) + "_eval.npz"
        res = dict([(REF, np.load(r1("temperature 0.05"))), ("round 1: base (temperature 0.1)", np.load(r1("base")))], **res)
    if REF not in res:
        sys.exit("the reference model has not finished training yet")
    # the first sweep's width-256 model (final weights, no selection) for continuity
    old = "ckpt3/sweep_pool_h256_o32_long"
    if os.path.exists(old + ".pt") and not os.path.exists(old + "_s2eval.npz") and not ROUND3:
        net = WT.Encoder(256, 32, "pool"); net.load_state_dict(torch.load(old + ".pt", weights_only=False, map_location="cpu")["net"])
        net = net.to(WT.pick_device()); net.eval()
        h1, h10 = hits(net, H, 1024)
        np.savez(old + "_s2eval.npz", h1=h1, h10=h10, params=sum(p.numel() for p in net.parameters()), best_step=20000, last_test=h1[:, TEST].mean())
    out = ["\n# %s (width 256; %d steps unless stated; best validation weights kept)\n"
           % ("Window length and market category (final configuration; %d wallets with at least %d orders)" % (len(H.ok), MIN_R3) if ROUND3
              else "Follow-up sweep: temperature, combinations, longer training" if ROUND2 else "Second architecture sweep", STEPS),
           "- Validation = the first 3 held-out windows per wallet, test = the last 5, among %d wallets" % len(H.ok),
           "- The last column compares test accuracy with the reference model (95% interval, resampling wallets)",
           "\n| Model | Parameters | Best step | Validation top-1 | Test top-1 | Test top-10 | Test top-1 at the final step | Test top-1 vs reference |", "|---|---|---|---|---|---|---|---|"]
    rows = list(res.items())
    if os.path.exists(old + "_s2eval.npz") and not ROUND2 and not ROUND3:
        rows.append(("first sweep: width 256, 20,000 steps, final weights", np.load(old + "_s2eval.npz")))
    b = res[REF]["h1"][:, TEST].mean(1)
    for name, z in rows:
        t = z["h1"][:, TEST].mean(1)
        if name == REF:
            diff = "reference"
        else:
            d = t - b
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            diff = "%+.1f (%+.1f to %+.1f)" % (100 * d.mean(), *(100 * np.percentile(bs, [2.5, 97.5])))
        out.append("| %s | %d | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %s |" % (
            name, z["params"], z["best_step"], 100 * z["h1"][:, VAL].mean(), 100 * t.mean(), 100 * z["h10"][:, TEST].mean(),
            100 * float(z["last_test"]), diff))
    missing = [n for n, _ in CONFIGS if n not in res]
    if missing:
        out.append("\n- Not finished or failed: " + ", ".join(missing))
    print("\n".join(out))
    if "--test" not in sys.argv:
        open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    os.makedirs("ckpt3", exist_ok=True)
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    if sys.argv[1] == "train":
        train([s for s in arg("--only", "").split(";") if s], int(arg("--steps", 0)))
    else:
        report()
