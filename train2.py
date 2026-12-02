#!/usr/bin/env python3
"""Predicts the 5-minute price move after an order, with full wallet histories.

    python3 train2.py --model gru_full --seconds 900     # resumes from ckpt2/ if present
    python3 report2.py                                   # compare all models on the test period

Models (all trained on the same orders, from nn_data2.npz)
    mlp_ctx    market state at the time of the order only
    mlp_thin   + the wallet's past average markout and order count inside the market sample
    mlp_full   + 11 summary statistics of the wallet's previous 200 orders across all markets
    gru_full   + a GRU over the wallet's previous 32 orders across all markets
Predictions for the validation and test periods are written at the end of every run.
"""
import argparse, os, time
import numpy as np, torch, torch.nn as nn

L, H, CLIP, NH = 32, 300, 0.3, 10


class Data:
    def __init__(self, path="nn_data2.npz"):
        d = np.load(path)
        self.ts, self.ev, self.cid, self.ptr = d["ts"], d["ev"], d["cid"], d["ptr"]
        self.dir = d["dir"].astype("float32")
        self.T1, self.T2 = int(d["T1"]), int(d["T2"])
        self.tr = np.flatnonzero(self.ts < self.T1 - H)
        self.va = np.flatnonzero((self.ts >= self.T1) & (self.ts < self.T2 - H))
        self.te = np.flatnonzero(self.ts >= self.T2)
        y = np.clip(d["mo300"], -CLIP, CLIP)
        self.s = float(y[self.tr].std())
        self.y = (y / self.s).astype("float32")
        ctx = d["ctx"]
        mu, sd = ctx[self.tr].mean(0), ctx[self.tr].std(0) + 1e-6
        self.ctx = ((ctx - mu) / sd).astype("float32")
        self.thin, self.summ = d["thin"], d["summ"]
        self.h = {k: d["h_" + k] for k in ["ts", "cid", "dir", "c", "lsize", "buy", "mo", "edge", "res"]}
        self.h["mo"] = np.clip(self.h["mo"], -CLIP, CLIP) / self.s

    def history(self, idx):
        """The previous L orders of the same wallet (any market), oldest first."""
        h = self.h
        j = self.ptr[idx][:, None] - np.arange(L, 0, -1)[None, :]
        now = self.ts[idx][:, None]
        dt = now - h["ts"][j]
        same = (h["cid"][j] == self.cid[idx][:, None]).astype("float32")
        ek = (h["res"][j] < now) & ~np.isnan(h["edge"][j])          # that market had already resolved
        mk = (dt > H) & ~np.isnan(h["mo"][j])                       # its 5-minute markout was already known
        f = np.empty((len(idx), L, NH), "float32")
        f[..., 0] = h["c"][j]
        f[..., 1] = h["lsize"][j] / 3
        f[..., 2] = h["buy"][j]
        f[..., 3] = np.log1p(dt) / 10
        f[..., 4] = same
        f[..., 5] = same * h["dir"][j] * self.dir[idx][:, None]
        f[..., 6] = ek
        f[..., 7] = np.where(ek, np.nan_to_num(h["edge"][j]), 0)
        f[..., 8] = mk
        f[..., 9] = np.where(mk, np.nan_to_num(h["mo"][j]), 0)
        return f

    def batch(self, idx, model):
        idx = np.sort(idx)
        flat = [self.ctx[idx]]
        if model != "mlp_ctx":
            flat.append(self.thin[idx])
        if model in ("mlp_full", "gru_full"):
            flat.append(self.summ[idx])
        hist = torch.from_numpy(self.history(idx)) if model == "gru_full" else None
        return (torch.from_numpy(np.concatenate(flat, 1)), hist), torch.from_numpy(self.y[idx])


class Net(nn.Module):
    def __init__(self, model, hid=32, drop=0.3):
        super().__init__()
        n_in = {"mlp_ctx": 8, "mlp_thin": 11, "mlp_full": 22, "gru_full": 22}[model]
        if model == "gru_full":
            self.emb = nn.Sequential(nn.Linear(NH, hid), nn.ReLU())
            self.gru = nn.GRU(hid, hid, batch_first=True)
            self.drop = nn.Dropout(drop)
            n_in += hid
        self.head = nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, flat, hist):
        if hist is not None:
            flat = torch.cat([flat, self.drop(self.gru(self.emb(hist))[0][:, -1])], 1)
        return self.head(flat).squeeze(1)


@torch.no_grad()
def predict(net, D, idx, model, bs=8192):
    net.eval()
    out = [net(*D.batch(idx[i:i + bs], model)[0]).numpy() for i in range(0, len(idx), bs)]
    net.train()
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gru_full", choices=["mlp_ctx", "mlp_thin", "mlp_full", "gru_full"])
    ap.add_argument("--seconds", type=float, default=900)
    ap.add_argument("--bs", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--seed", type=int, default=230)
    ap.add_argument("--fresh", action="store_true", help="ignore an existing checkpoint")
    a = ap.parse_args()
    t0 = time.time()
    torch.manual_seed(a.seed)
    D = Data()
    net = Net(a.model)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    os.makedirs("ckpt2", exist_ok=True)
    name = a.model + ("" if a.seed == 230 else "_s%d" % a.seed)
    path, step, log, best, best_state = "ckpt2/%s.pt" % name, 0, [], -1.0, None
    if os.path.exists(path) and not a.fresh:
        ck = torch.load(path, weights_only=False)
        net.load_state_dict(ck["net"]); opt.load_state_dict(ck["opt"])
        step, log, best, best_state = ck["step"], ck["log"], ck["best"], ck["best_state"]
    print("train %d  val %d  test %d  resume step %d" % (len(D.tr), len(D.va), len(D.te), step))
    rng = np.random.default_rng(a.seed + step)
    vidx = np.sort(np.random.default_rng(0).choice(D.va, min(150000, len(D.va)), replace=False))
    yv = D.y[vidx]
    lossf, run, n = nn.HuberLoss(delta=1.0), 0.0, 0
    gru = a.model == "gru_full"
    every = 400 if gru else 2000                              # validate this often; keep the best weights
    while time.time() - t0 < a.seconds - (40 if gru else 10):
        x, y = D.batch(rng.choice(D.tr, a.bs, replace=False), a.model)
        loss = lossf(net(*x), y)
        opt.zero_grad(); loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); step += 1; run += loss.item(); n += 1
        if step % every == 0:
            p = predict(net, D, vidx, a.model)
            log.append((step, run / n, float(np.corrcoef(p, yv)[0, 1])))
            run, n = 0.0, 0
            if log[-1][2] > best:                             # select on validation correlation
                best, best_state = log[-1][2], {k: v.clone() for k, v in net.state_dict().items()}
    torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "step": step, "log": log,
                "best": best, "best_state": best_state}, path)
    print("  ".join("%d:%.3f" % (s, c) for s, _, c in log[-12:]))
    if best_state is not None:
        net.load_state_dict(best_state)
    idx = np.sort(np.concatenate([D.va, D.te]))
    np.savez("ckpt2/pred_%s.npz" % name, idx=idx, pred=predict(net, D, idx, a.model) * D.s)
    print("%s: best val corr %.4f at step %d of %d; %.0fs this run"
          % (name, best, max(log, key=lambda l: l[2])[0] if log else 0, step, time.time() - t0))


if __name__ == "__main__":
    main()
