#!/usr/bin/env python3
"""Assign every market a category from its question text (keyword rules), aligned with the market
codes used in hist_cache.npz. Writes market_category.npz.

    python3 build_categories.py
"""
import json, re, collections
import numpy as np
from build_dataset2 import cid_map

CATS = ["weather", "crypto", "finance", "sports", "politics", "culture", "tech", "other"]
RULES = [   # first match wins, so the order matters
    ("weather", r"temperature|°[CF]|\brain(fall)?\b|\bsnow|hurricane|tornado|heat ?wave|weather"),
    ("crypto", r"bitcoin|\bbtc\b|ethereum|\beth\b|solana|\bsol\b|\bxrp\b|dogecoin|\bdoge\b|crypto|airdrop|\btoken\b|"
               r"memecoin|stablecoin|\bfdv\b|binance|coinbase|\bbnb\b|cardano|chainlink|hyperliquid|pump\.fun|megaeth"),
    ("finance", r"\bfed\b|interest rate|\bcpi\b|inflation|\bgdp\b|recession|unemployment|jobs report|earnings|\bipo\b|"
                r"s&p|nasdaq|\bspy\b|\bqqq\b|dow jones|stock|treasury|tariff|\([A-Z]{1,5}\)|market cap|gold \(|oil|crude"),
    ("sports", r"\bvs\.? |\bv\. |o/u|over/under|spread|win on 20\d\d|\bfc\b|\bnba\b|\bnfl\b|\bnhl\b|\bmlb\b|\bufc\b|"
               r"premier league|champions league|la liga|serie a|bundesliga|ligue 1|world cup|super bowl|olympic|medal|"
               r"grand prix|\bf1\b|tennis|\bopen:|wimbledon|counter-strike|dota|league of legends|valorant|\bbo[135]\b|"
               r"esports|stanley cup|finals|playoffs|championship|mvp|ballon|draft|boxing|golf|\bpga\b|cricket|"
               r"touchdown|goals?\b|points?\b|rebounds|assists|win the 20\d\d|exact score|win \d+-\d+|manager of|"
               r"\bgame \d|\bmap \d|\bset \d|gaming|\bnacl\b|\bvct\b|\blck\b|\blpl\b|\bhalftime|first half|1h |2h "),
    ("politics", r"election|trump|biden|harris|president|nominee|nomination|senate|congress|governor|primary|"
                 r"parliament|prime minister|minister|mayor|\bvote|ballot|democrat|republican|\bgop\b|putin|zelensky|"
                 r"netanyahu|ukraine|russia|israel|iran|gaza|ceasefire|war\b|nato|supreme court|impeach|cabinet|"
                 r"\bsay\b|tweet|post .* tweets|musk|white house|executive order|government shutdown|pope|polling"),
    ("culture", r"eurovision|big brother|oscar|grammy|emmy|golden globe|album|movie|box office|gross|netflix|"
                r"billboard|song|spotify|youtube|tiktok|\btv\b|season \d|survivor|bachelor|time person of the year|"
                r"taylor swift|kanye|drake|celebrity|award|rotten tomatoes|opening weekend|streams|mrbeast|chart"),
]
RULES.append(("tech", r"openai|chatgpt|\bgpt|gemini|anthropic|claude|grok|\bxai\b|\bai\b|model released|llm|"
                      r"apple|google|microsoft|nvidia|tesla|spacex|starship|launch|iphone|meta\b|codex|benchmark|arena"))
RX = [(c, re.compile(p, re.I)) for c, p in RULES]


def classify(q):
    for c, rx in RX:
        if rx.search(q or ""):
            return c
    return "other"


def main():
    d = np.load("nn_data.npz")
    cmap = cid_map(d)
    q = {}
    for l in open("data3/markets_meta.jsonl"):
        m = json.loads(l); q[m["condition_id"]] = m.get("question") or ""
    for l in open("data2/markets.jsonl"):
        m = json.loads(l); q.setdefault(m["condition_id"], m.get("question") or "")
    cat = np.full(len(cmap), CATS.index("other"), "int8")
    for cid, code in cmap.items():
        if cid in q:
            cat[code] = CATS.index(classify(q[cid]))
    np.savez("market_category.npz", cat=cat, names=np.array(CATS))
    h = np.load("hist_cache.npz")["cid"]
    by_market = collections.Counter(cat[[cmap[c] for c in q if c in cmap]])
    by_order = np.bincount(cat[h], minlength=len(CATS)) / len(h)
    print("category   markets   share of orders")
    for i, c in enumerate(CATS):
        print("%-9s %8d   %5.1f%%" % (c, by_market[i], 100 * by_order[i]))
    import random; random.seed(1)
    other = [x for x in q.values() if classify(x) == "other"]
    print("\nsample of 'other':"); [print(" ", x[:90]) for x in random.sample(other, 15)]


if __name__ == "__main__":
    main()
