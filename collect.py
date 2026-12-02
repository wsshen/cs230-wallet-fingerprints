#!/usr/bin/env python3
"""Collect resolved Polymarket markets and their wallet-level trades.

Zero dependencies (standard library only). Resumable: re-run to continue.

    python3 collect.py                 # default: ~2400 markets, spread evenly over months since 2024
    python3 collect.py --n-markets 500 # smaller, faster pull

Output (in ./data2):
    markets.jsonl            one resolved binary market per line
    trades/<conditionId>.csv.gz   taker trades: wallet, side, outcome_index, price, size, ts, tx
"""
import argparse, csv, gzip, json, os, random, sys, time
import urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

GAMMA = os.environ.get("GAMMA_URL", "https://gamma-api.polymarket.com")
DATA = os.environ.get("DATA_URL", "https://data-api.polymarket.com")
UA = {"User-Agent": "cs230-research/0.1", "Accept": "application/json"}


def get(url, params, retries=6):
    q = url + "?" + urllib.parse.urlencode(params)
    for i in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(q, headers=UA), timeout=60) as r:
                return json.loads(r.read().decode())
        except Exception as e:  # rate limit / transient errors: back off and retry
            code = getattr(e, "code", None)
            if code in (400, 404):
                return None
            time.sleep(min(60, 2 ** i) + random.random())
    return None


def parse_list(s):
    try:
        return json.loads(s) if isinstance(s, str) else (s or [])
    except Exception:
        return []


def kind_of(question, outcomes):
    o = [str(x).lower() for x in outcomes]
    if o == ["up", "down"] or "up or down" in (question or "").lower():
        return "crypto_updown"
    return "yes_no" if o == ["yes", "no"] else "sports_like"   # team names, Over/Under, ...


def months(date_min):
    y, m = int(date_min[:4]), int(date_min[5:7])
    now = time.gmtime()
    while (y, m) <= (now.tm_year, now.tm_mon):
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        yield "%04d-%02d-01" % (y, m), "%04d-%02d-01" % (ny, nm)
        y, m = ny, nm


def list_month(lo, hi, a):
    """Resolved binary markets ending in [lo, hi), highest volume first within the band."""
    out, offset = [], 0
    for _ in range(a.pages_per_month):
        page = get(GAMMA + "/markets", {
            "closed": "true", "limit": 500, "offset": offset,
            "volume_num_min": a.vol_min, "volume_num_max": a.vol_max,
            "end_date_min": lo + "T00:00:00Z", "end_date_max": hi + "T00:00:00Z",
            "order": "volumeNum", "ascending": "false"})
        if not page:
            break
        offset += len(page)
        for m in page:
            prices = parse_list(m.get("outcomePrices"))
            outcomes = parse_list(m.get("outcomes"))
            vol = float(m.get("volumeNum") or 0)
            end, start = m.get("endDate") or "", m.get("startDate") or m.get("createdAt") or ""
            if len(prices) != 2 or len(outcomes) != 2 or not m.get("conditionId"):
                continue
            try:
                p0, p1 = float(prices[0]), float(prices[1])
            except Exception:
                continue
            if {round(p0, 3), round(p1, 3)} != {0.0, 1.0}:   # skip 50/50 or unresolved
                continue
            if not (a.vol_min <= vol <= a.vol_max) or not (lo <= end[:10] < hi):
                continue
            try:   # market must have been open at least --min-days
                days = (time.mktime(time.strptime(end[:10], "%Y-%m-%d"))
                        - time.mktime(time.strptime(start[:10], "%Y-%m-%d"))) / 86400
            except Exception:
                continue
            if days < a.min_days:
                continue
            ev = (m.get("events") or [{}])[0] if isinstance(m.get("events"), list) else {}
            out.append({
                "id": m.get("id"), "condition_id": m["conditionId"],
                "question": m.get("question"), "slug": m.get("slug"),
                "outcomes": outcomes, "winner_index": 0 if p0 > 0.5 else 1,
                "kind": kind_of(m.get("question"), outcomes),
                "volume": vol, "start_date": start, "end_date": end,
                "closed_time": m.get("closedTime"), "neg_risk": m.get("negRisk"),
                "event_id": ev.get("id"), "event_slug": ev.get("slug"),
                "category": m.get("category"),
                "description": (m.get("description") or "")[:2000]})
        if len(page) < 500:
            break
    return out


def list_markets(a):
    """Same number of markets from every month, with a cap on sports-like and no short crypto."""
    rng = random.Random(230)
    ms = list(months(a.date_min))
    quota = max(1, -(-a.n_markets // len(ms)))
    picked = []
    for lo, hi in ms:
        cand = [m for m in list_month(lo, hi, a) if m["kind"] != "crypto_updown"]
        rng.shuffle(cand)
        sports = [m for m in cand if m["kind"] == "sports_like"][:int(quota * a.sports_share)]
        other = [m for m in cand if m["kind"] == "yes_no"][:quota - len(sports)]
        picked += sports + other
        print("  %s: %d candidates -> kept %d yes/no + %d sports-like"
              % (lo[:7], len(cand), len(other), len(sports)), flush=True)
    return picked


def pull_trades(cid, path, cap):
    """All taker trades for one market, newest first, paging by offset then by time."""
    seen, rows, end = set(), [], None
    while len(rows) < cap:
        new_in_window, offset, oldest = 0, 0, None
        while offset <= 10000:
            p = {"market": cid, "limit": 10000, "offset": offset, "takerOnly": "true"}
            if end is not None:
                p["end"] = end
            batch = get(DATA + "/trades", p)
            if not batch:
                break
            for t in batch:
                k = (t.get("transactionHash"), t.get("proxyWallet"), t.get("asset"),
                     t.get("size"), t.get("price"), t.get("timestamp"))
                ts = t.get("timestamp")
                if oldest is None or ts < oldest:
                    oldest = ts
                if k in seen:
                    continue
                seen.add(k)
                new_in_window += 1
                rows.append((t.get("proxyWallet"), t.get("side"), t.get("outcomeIndex"),
                             t.get("price"), t.get("size"), ts, t.get("transactionHash")))
            offset += len(batch)
            if len(batch) < 500:
                break
        # stop when the window was not full or shifting the time cursor found nothing new
        if new_in_window == 0 or offset < 10000 or oldest is None or oldest == end:
            break
        end = oldest
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wallet", "side", "outcome_index", "price", "size", "ts", "tx"])
        w.writerows(rows)
    os.replace(tmp, path)
    return len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data2")
    ap.add_argument("--n-markets", type=int, default=2400)
    ap.add_argument("--vol-min", type=float, default=100_000)
    ap.add_argument("--vol-max", type=float, default=2_000_000)
    ap.add_argument("--date-min", default="2024-01-01", help="first month of market end dates")
    ap.add_argument("--min-days", type=float, default=2, help="minimum days between start and end")
    ap.add_argument("--sports-share", type=float, default=0.25, help="max share of sports-like markets per month")
    ap.add_argument("--pages-per-month", type=int, default=8, help="500 markets scanned per page")
    ap.add_argument("--cap", type=int, default=30000, help="max trades per market")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    os.makedirs(os.path.join(a.out, "trades"), exist_ok=True)
    mpath = os.path.join(a.out, "markets.jsonl")
    if os.path.exists(mpath):
        markets = [json.loads(l) for l in open(mpath)]
        print("Reusing %d markets from %s" % (len(markets), mpath))
    else:
        print("Listing resolved markets month by month from %s ..." % a.date_min[:7])
        markets = list_markets(a)
        if not markets:
            sys.exit("No markets returned - check your network connection.")
        with open(mpath, "w") as f:
            for m in markets:
                f.write(json.dumps(m) + "\n")
        print("Saved %d markets" % len(markets))

    todo = [m for m in markets
            if not os.path.exists(os.path.join(a.out, "trades", m["condition_id"] + ".csv.gz"))]
    print("Pulling trades for %d markets (%d already done) ..." % (len(todo), len(markets) - len(todo)))
    done = total = 0
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(pull_trades, m["condition_id"],
                          os.path.join(a.out, "trades", m["condition_id"] + ".csv.gz"), a.cap): m
                for m in todo}
        for fu in as_completed(futs):
            done += 1
            try:
                total += fu.result()
            except Exception as e:
                print("  failed %s: %s" % (futs[fu]["condition_id"][:12], e))
            if done % 25 == 0 or done == len(todo):
                print("  %d/%d markets, %d trades, %.0fs" % (done, len(todo), total, time.time() - t0), flush=True)
    print("Done. Data is in %s/" % a.out)


if __name__ == "__main__":
    main()
