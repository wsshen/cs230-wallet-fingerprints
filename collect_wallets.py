#!/usr/bin/env python3
"""Pull each selected wallet's own trade history across ALL Polymarket markets.

    python3 collect_wallets.py           # reads wallets.csv, writes ./data3 (resumable)

Standard library only. For each wallet: its most recent --cap taker trades up to its last
trade in the market sample. Then the outcome of every market those trades touched.

Output (in ./data3):
    wallets/<address>.csv.gz   cid, side, outcome_index, price, size, ts
    markets_meta.jsonl         condition_id, winner_index, closed_time, end_date, ...
"""
import argparse, csv, gzip, json, os, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from collect import get, parse_list, GAMMA, DATA


def pull_wallet(addr, end, path, cap):
    rows, seen, offset = [], set(), 0
    while len(rows) < cap and offset <= 10000:
        batch = get(DATA + "/trades", {"user": addr, "limit": min(cap, 10000), "offset": offset,
                                       "takerOnly": "true", "end": end})
        if not batch:
            break
        for t in batch:
            k = (t.get("transactionHash"), t.get("asset"), t.get("size"), t.get("price"), t.get("timestamp"))
            if k in seen:
                continue
            seen.add(k)
            rows.append((t.get("conditionId"), t.get("side"), t.get("outcomeIndex"),
                         t.get("price"), t.get("size"), t.get("timestamp")))
        offset += len(batch)
        if len(batch) < 500:
            break
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cid", "side", "outcome_index", "price", "size", "ts"])
        w.writerows(rows[:cap])
    os.replace(tmp, path)
    return len(rows[:cap])


def pull_meta(cids):
    out = []
    page = get(GAMMA + "/markets", [("condition_ids", c) for c in cids] + [("closed", "true"), ("limit", len(cids))])
    for m in page or []:
        prices, outcomes = parse_list(m.get("outcomePrices")), parse_list(m.get("outcomes"))
        try:
            p0, p1 = float(prices[0]), float(prices[1])
            win = 0 if (p0 > 0.99 and p1 < 0.01) else 1 if (p1 > 0.99 and p0 < 0.01) else None
        except Exception:
            win = None
        ev = (m.get("events") or [{}])[0] if isinstance(m.get("events"), list) else {}
        out.append({"condition_id": m.get("conditionId"), "winner_index": win if len(outcomes) == 2 else None,
                    "outcomes": outcomes, "closed_time": m.get("closedTime"), "end_date": m.get("endDate"),
                    "start_date": m.get("startDate"), "volume": m.get("volumeNum"),
                    "neg_risk": m.get("negRisk"), "event_id": ev.get("id"), "question": m.get("question")})
    return out


def run(ex, jobs, label):
    done, total, t0 = 0, 0, time.time()
    for fu in as_completed(jobs):
        done += 1
        try:
            r = fu.result()
            total += r if isinstance(r, int) else len(r)
            if not isinstance(r, int):
                yield r
        except Exception as e:
            print("  failed: %s" % e)
        if done % 100 == 0 or done == len(jobs):
            print("  %s %d/%d, %d rows, %.0fs" % (label, done, len(jobs), total, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data3")
    ap.add_argument("--wallets", default="wallets.csv")
    ap.add_argument("--cap", type=int, default=5000, help="max trades per wallet")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    wd = os.path.join(a.out, "wallets")
    os.makedirs(wd, exist_ok=True)
    wl = list(csv.DictReader(open(a.wallets)))
    todo = [w for w in wl if not os.path.exists(os.path.join(wd, w["wallet"] + ".csv.gz"))]
    print("Step 1/2: trade histories for %d wallets (%d already done)" % (len(todo), len(wl) - len(todo)))
    with ThreadPoolExecutor(a.workers) as ex:
        jobs = [ex.submit(pull_wallet, w["wallet"], int(float(w["last_ts"])),
                          os.path.join(wd, w["wallet"] + ".csv.gz"), a.cap) for w in todo]
        for _ in run(ex, jobs, "wallets"):
            pass

    cids = set()
    for w in wl:
        p = os.path.join(wd, w["wallet"] + ".csv.gz")
        if os.path.exists(p):
            with gzip.open(p, "rt") as f:
                next(f, None)
                cids.update(line.split(",", 1)[0] for line in f)
    mpath = os.path.join(a.out, "markets_meta.jsonl")
    tried = os.path.join(a.out, "markets_tried.txt")
    have = set(open(tried).read().split()) if os.path.exists(tried) else set()
    need = sorted(c for c in cids - have if c.startswith("0x"))
    print("Step 2/2: outcomes for %d markets (%d already done)" % (len(need), len(cids & have)))
    chunks = [need[i:i + 40] for i in range(0, len(need), 40)]
    with ThreadPoolExecutor(a.workers) as ex, open(mpath, "a") as f, open(tried, "a") as ft:
        jobs = {ex.submit(pull_meta, c): c for c in chunks}
        done = found = 0
        for fu in as_completed(jobs):
            done += 1
            try:
                for m in fu.result():
                    f.write(json.dumps(m) + "\n")
                    found += 1
                ft.write("\n".join(jobs[fu]) + "\n")
            except Exception as e:
                print("  failed: %s" % e)
            if done % 100 == 0 or done == len(jobs):
                print("  markets %d/%d checked, %d resolved found" % (min(done * 40, len(need)), len(need), found), flush=True)
    print("Done. Data is in %s/" % a.out)


if __name__ == "__main__":
    main()
