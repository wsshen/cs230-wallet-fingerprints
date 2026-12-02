#!/usr/bin/env python3
"""Funding data for the wallets in funding_pairs.csv (standard library only; resumable).

    python3 collect_funding.py --check          # quick test of the data sources; run this first
    python3 collect_funding.py                  # full pull into ./data4

For each wallet:
  1. Polymarket's activity API gives its DEPOSIT and WITHDRAWAL records (time, amount, transaction hash).
  2. A public Polygon node (no account needed) gives each of those transactions' token transfers, which show
     who sent the money in (deposits) and where it went (withdrawals).
Optional: --explorer adds a block explorer's list of the wallet's earliest token transfers
(Blockscout, or Etherscan with --etherscan-key KEY).
"""
import argparse, csv, json, os, random, sys, time
import urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

DATA = "https://data-api.polymarket.com"
BLOCKSCOUT = "https://polygon.blockscout.com/api"
ETHERSCAN = "https://api.etherscan.io/v2/api"
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) cs230-research/0.1", "Accept": "application/json"}
RPCS = ["https://polygon-bor-rpc.publicnode.com", "https://polygon-rpc.com", "https://1rpc.io/matic"]
TRANSFER = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"   # ERC-20 Transfer event
RPC = [None]                                     # the node chosen by pick_rpc()


def rpc_batch(calls, tries=6):
    """One JSON-RPC batch request; returns results in the order of the calls."""
    body = json.dumps([{"jsonrpc": "2.0", "id": i, "method": m, "params": p} for i, (m, p) in enumerate(calls)]).encode()
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(RPC[0], data=body, headers=dict(UA, **{"Content-Type": "application/json"}))
            with urllib.request.urlopen(req, timeout=60) as r:
                res = json.loads(r.read().decode())
            if isinstance(res, dict):
                raise RuntimeError(str(res)[:200])
            if any("error" in x for x in res):
                raise RuntimeError(str([x["error"] for x in res if "error" in x][0])[:200])
            res = sorted(res, key=lambda x: x["id"])
            return [x.get("result") for x in res]
        except Exception as e:
            last = e
            time.sleep(min(60, 2 ** i) + random.random())
    raise RuntimeError("node request failed: %s" % str(last)[:200])


def pick_rpc():
    for u in RPCS:
        RPC[0] = u
        try:
            if rpc_batch([("eth_blockNumber", [])], tries=2)[0]:
                return u
        except Exception:
            continue
    RPC[0] = None
    return None


def money_moves(addr, act, batch=20):
    """Token transfers inside each deposit and withdrawal transaction that involve this wallet."""
    addr = addr.lower()
    kinds = {}
    for x in act:
        h = str(x.get("transactionHash") or "").lower()
        if h.startswith("0x") and x.get("type") in ("DEPOSIT", "WITHDRAWAL"):
            kinds[h] = x["type"].lower()
    hashes = list(kinds)
    out = []
    for i in range(0, len(hashes), batch):
        chunk = hashes[i:i + batch]
        for h, rc in zip(chunk, rpc_batch([("eth_getTransactionReceipt", [h]) for h in chunk])):
            for lg in (rc or {}).get("logs", []):
                t = lg.get("topics") or []
                if len(t) < 3 or t[0].lower() != TRANSFER:
                    continue
                frm, to = "0x" + t[1][-40:].lower(), "0x" + t[2][-40:].lower()
                if addr not in (frm, to):
                    continue
                out.append({"hash": h, "kind": kinds[h], "from": frm, "to": to, "contractAddress": lg.get("address", "").lower(),
                            "value": str(int(lg.get("data") or "0x0", 16)) if (lg.get("data") or "0x") != "0x" else "0"})
    return out


def fetch(url, params, tries=6):
    q = url + "?" + urllib.parse.urlencode(params)
    last = None
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=60) as r:
                body = json.loads(r.read().decode())
            # explorer APIs answer {"status": "0", "message": "...", "result": ...} on errors and on "no transactions"
            if isinstance(body, dict) and str(body.get("status")) == "0":
                msg = str(body.get("message", "")) + " " + str(body.get("result", ""))
                if "no transactions" in msg.lower() or "no records" in msg.lower():
                    return {"result": []}
                last = msg
                time.sleep(min(60, 2 ** i) + random.random())        # rate limit or temporary error
                continue
            return body
        except Exception as e:
            last = e
            if getattr(e, "code", None) in (400, 401, 403, 404):
                break
            time.sleep(min(60, 2 ** i) + random.random())
    raise RuntimeError("request failed: %s" % str(last)[:200])


def activity(addr):
    out, offset = [], 0
    while offset <= 5000:
        page = fetch(DATA + "/activity", {"user": addr, "type": "DEPOSIT,WITHDRAWAL", "excludeDepositsWithdrawals": "false",
                                          "start": 1, "limit": 500, "offset": offset, "sortDirection": "ASC"})
        if not page:
            break
        out += page
        offset += len(page)
        if len(page) < 500:
            break
    return out


def transfers(addr, key, pages):
    base, extra = (ETHERSCAN, {"chainid": 137, "apikey": key}) if key else (BLOCKSCOUT, {})
    out = []
    for p in range(1, pages + 1):
        body = fetch(base, dict(extra, module="account", action="tokentx", address=addr, sort="asc", page=p, offset=1000))
        res = body.get("result") or []
        if not isinstance(res, list):
            raise RuntimeError("unexpected explorer answer: %s" % str(res)[:200])
        out += [{k: t.get(k) for k in ("hash", "from", "to", "contractAddress", "tokenSymbol", "value", "tokenDecimal", "timeStamp")}
                for t in res]
        if len(res) < 1000:
            break
    return out


def one(addr, out, key, pages, explorer):
    path = os.path.join(out, addr + ".json")
    act = activity(addr)
    rec = {"wallet": addr, "activity": act, "transfers": money_moves(addr, act),
           "explorer_transfers": transfers(addr, key, pages) if explorer else []}
    with open(path + ".tmp", "w") as f:
        json.dump(rec, f)
    os.replace(path + ".tmp", path)
    return len(rec["activity"]), len(rec["transfers"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="funding_pairs.csv")
    ap.add_argument("--out", default="data4")
    ap.add_argument("--etherscan-key", default="")
    ap.add_argument("--pages", type=int, default=3, help="pages of 1,000 earliest token transfers per wallet")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--explorer", action="store_true", help="also fetch the earliest token transfers from a block explorer")
    a = ap.parse_args()
    pairs = list(csv.DictReader(open(a.pairs)))
    wallets = sorted({p["wallet_a"] for p in pairs} | {p["wallet_b"] for p in pairs})
    if a.check:
        w = wallets[0]
        print("Testing with wallet", w)
        try:
            act = activity(w)
            print("  Polymarket activity: OK, %d deposit/withdrawal records" % len(act))
            if act:
                print("    fields:", ", ".join(sorted(act[0].keys())))
                print("    first:", {k: act[0].get(k) for k in ("type", "usdcSize", "timestamp", "transactionHash")})
        except Exception as e:
            print("  Polymarket activity: FAILED -", e)
        node = pick_rpc()
        if not node:
            print("  Polygon node: FAILED - none of %s answered" % ", ".join(RPCS))
        else:
            try:
                mv = money_moves(w, act)
                print("  Polygon node (%s): OK, %d token transfers found in its deposit/withdrawal transactions" % (node, len(mv)))
                for m in mv[:3]:
                    print("    ", m)
            except Exception as e:
                print("  Polygon node (%s): FAILED - %s" % (node, e))
        if not a.explorer:
            return
        try:
            tr = transfers(w, a.etherscan_key, 1)
            print("  %s token transfers: OK, %d transfers" % ("Etherscan" if a.etherscan_key else "Blockscout", len(tr)))
            if tr:
                print("    first:", tr[0])
        except Exception as e:
            print("  %s token transfers: FAILED -" % ("Etherscan" if a.etherscan_key else "Blockscout"), e)
        return
    if not pick_rpc():
        sys.exit("No public Polygon node answered; check your connection and try again.")
    print("Using Polygon node", RPC[0])
    os.makedirs(a.out, exist_ok=True)
    todo = [w for w in wallets if not os.path.exists(os.path.join(a.out, w + ".json"))]
    print("%d wallets, %d to do" % (len(wallets), len(todo)), flush=True)
    t0, done, fails = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = {ex.submit(one, w, a.out, a.etherscan_key, a.pages, a.explorer): w for w in todo}
        for fu in as_completed(jobs):
            done += 1
            try:
                fu.result()
            except Exception as e:
                fails += 1
                print("  failed %s: %s" % (jobs[fu][:10], e), flush=True)
            if done % 50 == 0 or done == len(todo):
                print("  %d/%d wallets, %d failed, %.0fs" % (done, len(todo), fails, time.time() - t0), flush=True)
    print("Done. Run again to retry any failures.")


if __name__ == "__main__":
    main()
