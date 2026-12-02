#!/usr/bin/env python3
"""Do linked wallets share money? Uses the deposit and withdrawal records in data4/; appends to results.md.

    python3 analyze_funding.py [--hub 10]

Evidence for a pair of wallets (none of it was seen by the encoder):
  direct transfer   - the two wallets sent tokens to each other
  shared funder     - the same address sent USDC to both, excluding "hubs" (addresses that touch more than
                      --hub of our wallets: exchanges, bridges, Polymarket contracts)
  shared deposit    - the same transaction appears in both wallets' Polymarket deposit records
  shared payee      - both wallets withdrew money to the same (non-hub) address
  exclusive deposit - a deposit transaction that funded these two wallets and no other wallet in the sample
                      (deposit transactions shared by many wallets are batches, which co-active wallets share by chance)
"""
import glob, json, os, sys
import numpy as np, pandas as pd

HUB = int(sys.argv[sys.argv.index("--hub") + 1]) if "--hub" in sys.argv else 10
D = sys.argv[sys.argv.index("--data") + 1] if "--data" in sys.argv else "data4"
ZERO = "0x" + "0" * 40


def main():
    W = {}
    for f in glob.glob(os.path.join(D, "*.json")):
        r = json.load(open(f))
        w = r["wallet"].lower()
        fund, cp, pay = set(), set(), set()
        for t in r["transfers"] + r.get("explorer_transfers", []):
            a, b = (t.get("from") or "").lower(), (t.get("to") or "").lower()
            other = b if a == w else a
            if other and other != ZERO:
                cp.add(other)
            usdc_in = str(t.get("tokenSymbol", "")).upper().startswith("USDC") or t.get("kind") == "deposit"
            if b == w and a != ZERO and usdc_in:
                fund.add(a)
            if a == w and b != ZERO and t.get("kind") == "withdrawal":
                pay.add(b)
        dep = {str(x.get("transactionHash", "")).lower() for x in r["activity"] if x.get("type") == "DEPOSIT" and x.get("transactionHash")}
        W[w] = dict(fund=fund, cp=cp, pay=pay, dep=dep, n_tr=len(r["transfers"]), n_dep=len(dep))
    dep_deg = {}
    for v in W.values():
        for h in v["dep"]:
            dep_deg[h] = dep_deg.get(h, 0) + 1
    deg = {}
    for v in W.values():
        for c in v["cp"]:
            deg[c] = deg.get(c, 0) + 1
    hubs = {c for c, k in deg.items() if k > HUB}
    p = pd.read_csv("funding_pairs.csv")
    p["wallet_a"], p["wallet_b"] = p.wallet_a.str.lower(), p.wallet_b.str.lower()
    p = p[p.wallet_a.isin(W) & p.wallet_b.isin(W)].copy()
    ev = []
    for r in p.itertuples():
        a, b = W[r.wallet_a], W[r.wallet_b]
        direct = r.wallet_b in a["cp"] or r.wallet_a in b["cp"]
        shared_f = bool((a["fund"] & b["fund"]) - hubs)
        shared_cp = bool((a["cp"] & b["cp"]) - hubs - {r.wallet_a, r.wallet_b})
        shared_dep = bool(a["dep"] & b["dep"])
        shared_pay = bool((a["pay"] & b["pay"]) - hubs)
        excl = sum(1 for h in a["dep"] & b["dep"] if dep_deg[h] == 2)
        ev.append((direct, shared_f, shared_cp, shared_dep, shared_pay, excl > 0, excl))
    p[["direct_transfer", "shared_funder", "shared_counterparty", "shared_deposit", "shared_payee",
       "exclusive_deposit", "n_exclusive_deposits"]] = ev
    p["any_money_link"] = p.direct_transfer | p.shared_funder | p.exclusive_deposit | p.shared_payee
    p.to_csv("funding_evidence.csv", index=False)
    out = ["\n# On-chain funding check for linked wallets\n",
           "- %d wallets with funding data; %d token transfers in total; %d hub addresses excluded (touching more than %d of our wallets)"
           % (len(W), sum(v["n_tr"] for v in W.values()), len(hubs), HUB),
           "- None of this evidence was available to the encoder.\n",
           "| Pairs | Number | Direct transfer | Shared funder | Shared payee | Any shared deposit transaction | Deposit transaction exclusive to the pair | Any money link |",
           "|---|---|---|---|---|---|---|---|"]
    groups = list(p.group.unique())
    rows = [(g, p[p.group == g]) for g in groups]
    for g in [x for x in groups if x.startswith("candidate")]:
        rows.append((g + ", strongly confirmed", p[(p.group == g) & p.strong]))
    pct = lambda s: "%d (%.0f%%)" % (s.sum(), 100 * s.mean()) if len(s) else "-"
    for name, d in rows:
        out.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (name, len(d), pct(d.direct_transfer), pct(d.shared_funder),
                   pct(d.shared_payee), pct(d.shared_deposit), pct(d.exclusive_deposit), pct(d.any_money_link)))
    dd = np.array(list(dep_deg.values()))
    out.append("\n- Deposit transactions: %d; %d funded two or more of our wallets, the largest %d. Shared batches are common among"
               " wallets active at the same time, so only transactions exclusive to a pair count as a money link." % (len(dd), (dd > 1).sum(), dd.max()))
    out.append("- Pairs with an exclusive deposit transaction (all groups, each pair once): %d distinct pairs"
               % len({frozenset((r.wallet_a, r.wallet_b)) for r in p[p.exclusive_deposit].itertuples()}))
    cov = {w: v["n_tr"] > 0 for w, v in W.items()}
    out.append("- Coverage: token transfers involving the wallet were found in its deposit/withdrawal transactions for only %d of %d wallets,"
               " so the funder and payee columns are close to empty by construction, not evidence of absence." % (sum(cov.values()), len(cov)))
    n_dep = np.array([v["n_dep"] for v in W.values()])
    out.append("\n- Wallets with no deposit records (funded some other way, e.g. by trading or transfers we cannot see): %d of %d"
               % ((n_dep == 0).sum(), len(n_dep)))
    print("\n".join(out))
    if "--no-save" not in sys.argv:
        open("results.md", "a").write("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
