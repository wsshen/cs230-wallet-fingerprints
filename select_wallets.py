#!/usr/bin/env python3
"""Pick the most active wallets in the market sample; their full histories are pulled next.

    python3 select_wallets.py data2      # writes wallets.csv (address, last trade time, orders in sample)
"""
import sys, warnings
import prelim as P

warnings.simplefilter("ignore", FutureWarning)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
mk, t = P.load()
t = t[t["ok"]]
g = t.groupby("wallet", observed=True).ts.agg(["size", "min", "max"]).sort_values("size", ascending=False).head(N)
g.columns = ["n_sample", "first_ts", "last_ts"]
g.to_csv("wallets.csv", index_label="wallet")
print("%d wallets, %d-%d trades each in the sample, %.0f%% of sample trades"
      % (len(g), g.n_sample.min(), g.n_sample.max(), 100 * g.n_sample.sum() / len(t)))
