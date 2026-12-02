#!/usr/bin/env python3
"""Compare the full-history models on the test period (predictions averaged over seeds).
Appends a table and event-bootstrap confidence intervals to results.md."""
import glob, re
import numpy as np, pandas as pd
import train2, prelim as P

NAMES = [("mlp_ctx", "MLP, market state"), ("mlp_thin", "+ wallet summary from the market sample"),
         ("mlp_full", "+ summary of the wallet's last 200 orders, all markets"),
         ("gru_full", "+ GRU over the wallet's last 32 orders, all markets")]


def main():
    D = train2.Data()
    y = D.y * D.s
    te, va = D.te, D.va
    preds, nseed = {}, {}
    for key, _ in NAMES:
        fs = [f for f in glob.glob("ckpt2/pred_%s*.npz" % key) if re.fullmatch(r"pred_%s(_s\d+)?\.npz" % key, f.split("/")[-1])]
        if not fs:
            continue
        full = np.zeros(len(y))
        for f in fs:
            z = np.load(f)
            full[z["idx"]] += z["pred"] / len(fs)
        preds[key], nseed[key] = full, len(fs)
    A = np.column_stack([D.ctx, np.ones(len(y))]).astype("float64")
    lin = A @ np.linalg.lstsq(A[D.tr], y[D.tr].astype("float64"), rcond=None)[0]

    out = ["\n# Neural network test with full wallet histories\n",
           "- Orders by the 4,000 pulled wallets with at least 32 earlier orders: train %d, validation %d, test %d (test starts %s)"
           % (len(D.tr), len(va), len(te), str(np.datetime64(D.T2, "s"))[:10]),
           "- Each model adds inputs to the one above it. Predictions are averaged over seeds.\n",
           "| Model | Seeds | Validation corr | Test corr | Test rank corr | Top minus bottom decile |", "|---|---|---|---|---|---|"]
    ev = pd.Series(D.ev[te])
    for key, name in [("lin", "Linear, market state")] + NAMES:
        if key != "lin" and key not in preds:
            continue
        p = lin if key == "lin" else preds[key]
        pt, yt = p[te], y[te]
        r = pd.Series(pt).rank(method="first")
        top, bot = (r > 0.9 * len(r)).values, (r <= 0.1 * len(r)).values
        m, t = P.cluster_t(pd.Series(np.r_[yt[top], -yt[bot]]), pd.Series(np.r_[ev[top].values, ev[bot].values]))
        out.append("| %s | %s | %.3f | %.3f | %.3f | %+.4f (t=%.1f) |" % (
            name, "-" if key == "lin" else nseed[key], np.corrcoef(p[va], y[va])[0, 1], np.corrcoef(pt, yt)[0, 1],
            P.sp(pd.Series(pt), pd.Series(yt)), 2 * m, t))

    # event-clustered bootstrap of differences in test correlation
    def stats(p):
        return pd.DataFrame({"e": D.ev[te], "n": 1.0, "p": p[te], "y": y[te], "pp": p[te] ** 2, "yy": y[te] ** 2,
                             "py": p[te] * y[te]}).groupby("e").sum().values

    def corr(S):
        n, p, sy, pp, yy, py = S.sum(0)
        return (py / n - p / n * sy / n) / np.sqrt((pp / n - (p / n) ** 2) * (yy / n - (sy / n) ** 2))
    S = {k: stats(v) for k, v in preds.items()}
    rng = np.random.default_rng(0)
    ne = len(next(iter(S.values())))
    out += ["\nDifference in test correlation (95%% interval from resampling the %d test events):\n" % ne]
    for a, b in [("mlp_thin", "mlp_ctx"), ("mlp_full", "mlp_ctx"), ("gru_full", "mlp_full"), ("gru_full", "mlp_ctx")]:
        if a in S and b in S:
            ds = []
            for _ in range(2000):
                i = rng.integers(0, ne, ne)
                ds.append(corr(S[a][i]) - corr(S[b][i]))
            out.append("- %s minus %s: %+.4f (%+.4f to %+.4f)" % (a, b, corr(S[a]) - corr(S[b]), *np.percentile(ds, [2.5, 97.5])))
    print("\n".join(out))
    open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
