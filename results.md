# Preliminary results: wallet skill on Polymarket

## Data
- Markets: 2032, trades: 7779439, wallets: 912628
- Trades at prices 0.05-0.95 (used for skill): 4324744
- Date range: 2023-10-05 to 2026-10-05
- Trades per wallet: median 3, 90th pct 10; top 1% of wallets make 46% of trades
- Average taker edge per share: -0.0040 (t=-1.4, clustered by market)

## Time split
- Skill fitted on markets resolved before 2025-08-19; test markets opened after 2026-03-28
- Validation markets: 336, test markets: 311

## 1. Does skill persist?
- Wallets with >=10 trades before and after: 2013
- Spearman correlation, past skill vs future edge: -0.039 (95% CI -0.081 to 0.007)
- Same with the unshrunk past mean: -0.037

| Past-skill quintile | Wallets | Past skill | Future edge per share |
|---|---|---|---|
| Q1 (worst) | 403 | -0.0961 | +0.0203 |
| Q2 | 402 | -0.0264 | +0.0134 |
| Q3 | 403 | +0.0027 | -0.0048 |
| Q4 | 402 | +0.0313 | -0.0013 |
| Q5 (best) | 403 | +0.0960 | +0.0030 |

## 2. Do trades by skilled wallets do better? (test markets, each trade one observation)
- Test trades: 1069108; from wallets with a track record: 159764 (15%)

| Wallet group | Trades | Mean edge | t-stat |
|---|---|---|---|
| Q1 (worst) | 31953 | +0.0057 | 0.3 |
| Q2 | 31953 | +0.0069 | 0.5 |
| Q3 | 31952 | +0.0105 | 0.7 |
| Q4 | 31953 | +0.0002 | 0.0 |
| Q5 (best) | 31953 | -0.0012 | -0.1 |
| No track record | 909344 | -0.0058 | -0.7 |

- Following the best quintile and fading the worst: -0.0035 per share (t=-0.4)

## 3. Does skill-weighted order flow beat the price? (one forecast per market, at mid-life)
- Validation markets with a usable snapshot: 201, test: 169

| Forecast | Brier | Log loss | Brier change vs price (95% CI) |
|---|---|---|---|
| Market price | 0.2018 | 0.5880 | baseline |
| Recalibrated price | 0.2028 | 0.5894 | +0.0010 (-0.0090 to +0.0102) |
| Price + raw flow | 0.2057 | 0.5966 | +0.0038 (-0.0069 to +0.0138) |
| Price + skill-weighted flow | 0.2129 | 0.6114 | +0.0110 (-0.0029 to +0.0253) |

- Share of pre-snapshot volume from wallets with any history: 34%
- Negative Brier change means better than the price.

# Follow-up tests (more power)

- 7779439 fills merged into 7524843 orders; 4125095 at prices 0.05-0.95 are used below
- Wallets: 576032; with >=20 orders: 21891; with >=100: 3279

## Sample by market type
| Type | Markets | Orders | Taker edge to resolution | 5-minute markout | 1-hour markout |
|---|---|---|---|---|---|
| sports-like | 424 | 1001812 | +0.0014 (t=0.4) | -0.0032 (t=-11.4) | -0.0045 (t=-4.8) |
| yes/no | 1438 | 3123283 | -0.0056 (t=-1.6) | -0.0030 (t=-19.2) | -0.0032 (t=-6.5) |

## A. Is skill a stable wallet trait? (random halves of events, same period)
| Measure | Wallets (>=20 orders per half) | Spearman between halves |
|---|---|---|
| Edge to resolution | 5771 | 0.035 (95% CI 0.009 to 0.068) |
| 5-minute markout | 4260 | 0.216 (95% CI 0.185 to 0.247) |
| 1-hour markout | 5378 | 0.057 (95% CI 0.028 to 0.086) |

## B. Does 5-minute markout persist? (skill from orders before 2025-07-24, tested after)
- Test orders from wallets with >=20 earlier orders: 268780 of 2566709

| Past-skill quintile | Orders | Wallets | Future 5-minute markout |
|---|---|---|---|
| Q1 (worst) | 42055 | 874 | -0.0033 (t=-4.3) |
| Q2 | 42055 | 266 | -0.0028 (t=-3.7) |
| Q3 | 42055 | 39 | -0.0001 (t=-0.2) |
| Q4 | 42055 | 222 | -0.0005 (t=-1.0) |
| Q5 (best) | 42055 | 501 | +0.0064 (t=6.4) |

- Best minus worst quintile: +0.0049 (t=8.7) per share

- Wallet-level Spearman, past vs future markout: 0.350 (706 wallets)
- Edge to resolution for the same quintiles, test markets opened after the cutoff only:

| Past-skill quintile | Orders | Wallets | Future edge to resolution |
|---|---|---|---|
| Q1 (worst) | 44008 | 808 | -0.0101 (t=-1.3) |
| Q2 | 44007 | 261 | +0.0244 (t=0.9) |
| Q3 | 44008 | 117 | -0.0312 (t=-0.8) |
| Q4 | 44007 | 156 | -0.0157 (t=-0.4) |
| Q5 (best) | 44008 | 546 | +0.0015 (t=0.2) |

- Best minus worst quintile: +0.0058 (t=1.0) per share

Best minus worst quintile by market type (5-minute markout):

- sports-like: +0.0080 (t=4.7), 16090 orders
- yes/no: +0.0041 (t=5.8), 68022 orders

## B. Does 1-hour markout persist? (skill from orders before 2025-07-24, tested after)
- Test orders from wallets with >=20 earlier orders: 283235 of 2566709

| Past-skill quintile | Orders | Wallets | Future 1-hour markout |
|---|---|---|---|
| Q1 (worst) | 54117 | 720 | +0.0002 (t=0.1) |
| Q2 | 54117 | 676 | -0.0046 (t=-3.3) |
| Q3 | 54117 | 323 | +0.0009 (t=0.7) |
| Q4 | 54117 | 174 | -0.0014 (t=-0.9) |
| Q5 (best) | 54117 | 960 | +0.0045 (t=1.5) |

- Best minus worst quintile: +0.0021 (t=1.2) per share

- Wallet-level Spearman, past vs future markout: 0.112 (977 wallets)
- Edge to resolution for the same quintiles, test markets opened after the cutoff only:

| Past-skill quintile | Orders | Wallets | Future edge to resolution |
|---|---|---|---|
| Q1 (worst) | 46337 | 640 | -0.0037 (t=-0.2) |
| Q2 | 46337 | 684 | -0.0050 (t=-0.3) |
| Q3 | 46337 | 239 | -0.0022 (t=-0.1) |
| Q4 | 46337 | 224 | -0.0335 (t=-1.4) |
| Q5 (best) | 46337 | 895 | +0.0146 (t=1.6) |

- Best minus worst quintile: +0.0092 (t=0.8) per share

## C. Does edge to resolution persist? (skill from markets resolved before 2025-07-24, tested on markets opened after)
- Test markets: 754; test orders from wallets with a track record: 231256 of 2386434

| Past-skill quintile | Orders | Wallets | Future edge to resolution |
|---|---|---|---|
| Q1 (worst) | 46252 | 774 | +0.0014 (t=0.1) |
| Q2 | 46251 | 493 | -0.0259 (t=-1.3) |
| Q3 | 46251 | 247 | -0.0270 (t=-0.8) |
| Q4 | 46251 | 702 | +0.0024 (t=0.3) |
| Q5 (best) | 46251 | 574 | +0.0182 (t=0.8) |

- Best minus worst quintile: +0.0084 (t=0.6) per share


# Neural network test with full wallet histories

- Orders by the 4,000 pulled wallets with at least 32 earlier orders: train 821097, validation 194107, test 339389 (test starts 2026-04-28)
- Each model adds inputs to the one above it. Predictions are averaged over seeds.

| Model | Seeds | Validation corr | Test corr | Test rank corr | Top minus bottom decile |
|---|---|---|---|---|---|
| Linear, market state | - | 0.057 | 0.093 | 0.107 | +0.0205 (t=3.3) |
| MLP, market state | 3 | 0.079 | 0.104 | 0.142 | +0.0281 (t=3.9) |
| + wallet summary from the market sample | 3 | 0.083 | 0.106 | 0.175 | +0.0305 (t=4.5) |
| + summary of the wallet's last 200 orders, all markets | 3 | 0.087 | 0.104 | 0.168 | +0.0289 (t=4.3) |
| + GRU over the wallet's last 32 orders, all markets | 2 | 0.084 | 0.110 | 0.171 | +0.0289 (t=4.2) |

Difference in test correlation (95% interval from resampling the 235 test events):

- mlp_thin minus mlp_ctx: +0.0018 (-0.0086 to +0.0133)
- mlp_full minus mlp_ctx: -0.0007 (-0.0134 to +0.0136)
- gru_full minus mlp_full: +0.0063 (-0.0084 to +0.0199)
- gru_full minus mlp_ctx: +0.0057 (-0.0096 to +0.0206)

# Does the order of events matter? GRU against an order-blind encoder

- Both trained with the same data and loss for 8683 steps; 8 held-out windows per wallet, 31488 queries in total

| Encoder | Parameters | Top-1 | Top-10 | Top-1 with events shuffled |
|---|---|---|---|---|
| GRU (reads events in order) | 36064 | 39.1% | 71.6% | 37.9% |
| Pooled MLP (order-blind) | 27680 | 39.2% | 71.2% | 39.2% |

- Pooled minus GRU, top-1: +0.1 points (95% interval -0.4 to +0.6, resampling wallets)
- Top-1 during training (single query per wallet), step: GRU / pooled: 957: 34.8% / 41.2%, 2431: 42.9% / 47.2%, 3894: 45.4% / 48.6%, 5510: 48.2% / 49.3%, 7124: 49.2% / 49.9%, 8683: 50.3% / 51.2%

# Architecture comparison (every encoder trained for 20000 steps, same data and loss)

- Held-out re-identification among 3936 wallets, 8 windows per wallet

| Encoder | Hidden size | Embedding size | Parameters | Top-1 | Top-10 | Top-1 vs reference (95% interval) |
|---|---|---|---|---|---|---|
| Pooled MLP | 64 | 32 | 27680 | 40.5% | 72.5% | reference |
| Pooled MLP | 256 | 32 | 405536 | 43.9% | 76.4% | +3.3 (+2.8 to +3.9) |
| Pooled MLP | 512 | 32 | 1597472 | 43.2% | 76.2% | +2.7 (+2.0 to +3.3) |
| Pooled MLP | 1024 | 32 | 6340640 | 42.3% | 74.3% | +1.8 (+1.0 to +2.5) |
| Pooled MLP | 512 | 64 | 1613888 | 43.7% | 75.6% | +3.1 (+2.5 to +3.8) |
| Attention pooling | 512 | 32 | 1597985 | 43.7% | 76.0% | +3.2 (+2.6 to +3.8) |
| GRU | 64 | 32 | 36064 | 40.5% | 73.4% | +0.0 (-0.5 to +0.6) |
| GRU | 256 | 32 | 537376 | 42.1% | 75.1% | +1.5 (+0.9 to +2.2) |

# Second architecture sweep (width 256 unless stated; 15000 steps; best validation weights kept)

- Validation = the first 3 held-out windows per wallet, test = the last 5, among 3936 wallets
- The last column compares test accuracy with the base model (95% interval, resampling wallets)

| Model | Parameters | Best step | Validation top-1 | Test top-1 | Test top-10 | Test top-1 at the final step | Test top-1 vs base |
|---|---|---|---|---|---|---|---|
| base | 405536 | 10000 | 50.8% | 38.8% | 71.5% | 38.7% | reference |
| cosine schedule | 405536 | 14000 | 51.6% | 39.6% | 72.6% | 39.4% | +0.7 (+0.1 to +1.4) |
| dropout 0.1 | 405536 | 13000 | 49.2% | 37.6% | 70.7% | 36.9% | -1.2 (-1.8 to -0.6) |
| dropout 0.3 | 405536 | 14000 | 46.3% | 35.8% | 68.7% | 35.5% | -3.0 (-3.6 to -2.4) |
| weight decay 0.01 | 405536 | 14000 | 51.0% | 38.6% | 71.6% | 38.5% | -0.2 (-0.9 to +0.4) |
| layer norm | 406560 | 13000 | 51.5% | 39.7% | 72.5% | 39.6% | +0.9 (+0.3 to +1.5) |
| layer norm, depth 2 | 669984 | 13000 | 51.5% | 38.6% | 72.4% | 39.0% | -0.2 (-0.9 to +0.4) |
| layer norm, depth 3 | 933408 | 11000 | 52.1% | 39.5% | 72.5% | 38.7% | +0.6 (-0.0 to +1.3) |
| pooling adds spread | 471072 | 14000 | 52.2% | 39.1% | 72.1% | 39.2% | +0.3 (-0.4 to +0.9) |
| temperature 0.05 | 405536 | 15000 | 55.4% | 42.4% | 74.4% | 42.4% | +3.6 (+2.9 to +4.2) |
| temperature 0.2 | 405536 | 6000 | 37.9% | 28.5% | 62.4% | 25.9% | -10.3 (-11.0 to -9.6) |
| attention between orders x1 | 933664 | 14000 | 53.3% | 39.7% | 72.5% | 39.4% | +0.9 (+0.2 to +1.5) |
| attention between orders x2 | 1460768 | 14000 | 54.1% | 40.5% | 72.7% | 40.2% | +1.7 (+1.0 to +2.4) |
| batch 1024 | 405536 | 5000 | 50.8% | 38.4% | 71.3% | 37.7% | -0.4 (-1.0 to +0.2) |
| width 512, dropout 0.2, cosine | 1597472 | 15000 | 50.6% | 38.8% | 71.8% | 38.8% | -0.0 (-0.7 to +0.7) |
| batch 2048 | 405536 | 9000 | 50.7% | 37.9% | 71.2% | 36.7% | -0.9 (-1.6 to -0.3) |
| width 1024, dropout 0.3, cosine | 6340640 | 12000 | 51.4% | 38.6% | 72.0% | 38.6% | -0.2 (-0.9 to +0.5) |
| first sweep: width 256, 20,000 steps, final weights | 405536 | 20000 | 51.5% | 39.3% | 72.4% | 39.3% | +0.5 (-0.2 to +1.1) |

# Follow-up sweep: temperature, combinations, longer training (width 256; 15000 steps unless stated; best validation weights kept)

- Validation = the first 3 held-out windows per wallet, test = the last 5, among 3936 wallets
- The last column compares test accuracy with the reference model (95% interval, resampling wallets)

| Model | Parameters | Best step | Validation top-1 | Test top-1 | Test top-10 | Test top-1 at the final step | Test top-1 vs reference |
|---|---|---|---|---|---|---|---|
| round 1: temperature 0.05 | 405536 | 15000 | 55.4% | 42.4% | 74.4% | 42.4% | reference |
| round 1: base (temperature 0.1) | 405536 | 10000 | 50.8% | 38.8% | 71.5% | 38.7% | -3.6 (-4.2 to -2.9) |
| temperature 0.03 | 405536 | 14000 | 55.2% | 42.3% | 74.2% | 42.4% | -0.1 (-0.8 to +0.5) |
| temperature 0.02 | 405536 | 15000 | 55.1% | 42.2% | 74.6% | 42.2% | -0.1 (-0.8 to +0.5) |
| temperature 0.01 | 405536 | 15000 | 55.0% | 42.3% | 74.4% | 42.3% | -0.0 (-0.7 to +0.6) |
| temperature 0.05, layer norm, cosine | 406560 | 14000 | 56.1% | 42.9% | 75.5% | 43.1% | +0.5 (-0.1 to +1.1) |
| temperature 0.05, 40,000 steps, cosine | 405536 | 37000 | 56.1% | 42.4% | 74.7% | 42.2% | +0.0 (-0.6 to +0.7) |
| temperature 0.05, attention x2, layer norm, cosine | 1460768 | 13000 | 60.3% | 45.5% | 76.5% | 45.4% | +3.1 (+2.4 to +3.8) |
| temperature 0.03, attention x2, layer norm, cosine | 1460768 | 14000 | 60.3% | 46.2% | 76.4% | 46.0% | +3.9 (+3.2 to +4.6) |
| temperature 0.05, attention x2, layer norm, cosine, 40,000 steps | 1460768 | 37000 | 60.8% | 45.0% | 75.1% | 44.9% | +2.7 (+1.9 to +3.4) |

# Final encoder: re-run of the earlier analyses

Final encoder: temperature 0.05, attention x2, layer norm, cosine, 40,000 steps, best weights by validation.

## Learned vs hand-built, on the new test (last 5 held-out windows per wallet, 3936 wallets, 19680 queries)

| Method | Top-1 | Top-10 |
|---|---|---|
| Window means and spreads | 11.0% | 30.2% |
| Window means and spreads, with a fitted metric (LDA) | 19.1% | 46.2% |
| Histograms of every input + two joint histograms | 23.5% | 50.3% |
| Histograms of every input + two joint histograms, with a fitted metric (LDA) | 28.8% | 57.6% |
| Round 1 base encoder (width 256, temperature 0.1) | 38.8% | 71.5% |
| Final encoder (attention x2, layer norm, cosine, temperature 0.05) | 45.0% | 75.1% |

- Final encoder minus the best hand-built method: +16.2 points (95% interval +15.3 to +17.1)
- Drift: top-1 for each held-out window, earliest to latest: 65.7%, 60.9%, 55.8%, 52.8%, 49.1%, 45.8%, 40.7%, 36.9%

## Linked wallets, final encoder
- Same wallet, early vs late orders: median similarity 0.880. Two different wallets: median -0.004, 99.9th percentile 0.680
- Candidate pairs: each is the other's nearest neighbour, and across time they are as similar as a typical wallet is to itself: **114 pairs** (228 wallets of 3936)

Evidence the encoder never saw (it has no market identities and no dates):

| Pairs | Number | Median share of markets in common | Median share of trades in the same market and minute | Pairs with >10% same-minute trades | Median overlap of active days |
|---|---|---|---|---|---|
| Candidate linked pairs | 114 | 0.133 | 0.012 | 34% | 0.38 |
| Mutual nearest neighbours below the threshold | 860 | 0.020 | 0.000 | 8% | 0.20 |
| Random pairs | 2000 | 0.000 | 0.000 | 0% | 0.01 |

- Candidate pairs that also trade the same markets in the same minutes (>10% of trades and >10% of markets): 36
- Candidate pairs never active at the same time (one stops before the other starts): 27
- Random pairs meeting the same two thresholds: 0 of 2000
- Overlap with the first encoder's candidates: 61 of 114 pairs are shared; of the strongly confirmed pairs, 17 of 36 are shared

## Final encoder: does the embedding predict a wallet's later results?
Inputs come from each wallet's first 70% of orders, targets from its last 30%. Rank correlation between prediction and outcome, 5-fold cross-validation over 3936 wallets (ridge regression).

| Target | Wallets | Past value of the same quantity | Histogram descriptor (86 numbers) | Learned embedding (32 numbers) | Embedding + past value |
|---|---|---|---|---|---|
| Profit per share, later period | 3932 | 0.212 | 0.194 | 0.202 | 0.245 |
| Return on money staked, later period | 3932 | 0.118 | 0.202 | 0.226 | 0.235 |
| 5-minute markout, later period | 1971 | 0.253 | 0.266 | 0.269 | 0.289 |
| Volume traded, later period | 3936 | 0.940 | 0.896 | 0.728 | 0.941 |
| Orders per day, later period | 3936 | 0.643 | 0.801 | 0.660 | 0.772 |

Will the wallet be profitable in the later period? (3932 wallets, 43% are). Area under the ROC curve, 0.5 = guessing:

- Past value of the same quantity: 0.572
- Histogram descriptor (86 numbers): 0.630
- Learned embedding (32 numbers): 0.635
- Embedding + past value: 0.638

## Split wallets, final encoder (note: it trained on these wallets' early orders)

| How the wallet was split | Method | A half's nearest neighbour is its twin | Both halves pick each other | Recovered at similarity 0.95 |
|---|---|---|---|---|
| Each order assigned at random | Learned embedding | 99.0% | 98.8% | 98% |
| Each order assigned at random | Histogram descriptor | 99.2% | 99.2% | 97% |
| Each market assigned to one half | Learned embedding | 97.7% | 96.7% | 86% |
| Each market assigned to one half | Histogram descriptor | 92.9% | 91.7% | 62% |

## Final encoder on wallets it never saw (936 wallets; chance top-1 0.11%)

| Method | Test top-1 (last 5 windows) | Test top-10 | Top-1, all 8 held-out windows |
|---|---|---|---|
| Histograms with a fitted metric (best hand-built; metric fitted on the other wallets) | 42.3% | 73.2% | 46.8% |
| First pooled encoder, never saw these wallets | 47.8% | 81.4% | 52.7% |
| Final encoder, trained on these wallets' early orders | 60.4% | 85.6% | 65.7% |
| Final encoder, never saw these wallets | 50.3% | 82.2% | 54.6% |
- Final encoder, never saw these wallets minus final encoder, trained on these wallets' early orders: -10.1 points (95% interval -11.7 to -8.4)
- Final encoder, never saw these wallets minus histograms with a fitted metric: +8.0 points (95% interval +6.1 to +9.9)

# On-chain funding check for linked wallets

- 1389 wallets with funding data; 11094 token transfers in total; 5 hub addresses excluded (touching more than 10 of our wallets)
- None of this evidence was available to the encoder.

| Pairs | Number | Direct transfer | Shared funder | Shared payee | Any shared deposit transaction | Deposit transaction exclusive to the pair | Any money link |
|---|---|---|---|---|---|---|---|
| candidate (final encoder) | 114 | 0 (0%) | 0 (0%) | 1 (1%) | 19 (17%) | 2 (2%) | 3 (3%) |
| candidate (first encoder) | 161 | 0 (0%) | 0 (0%) | 1 (1%) | 27 (17%) | 3 (2%) | 3 (2%) |
| control: nearest neighbours below threshold | 300 | 0 (0%) | 0 (0%) | 1 (0%) | 16 (5%) | 0 (0%) | 1 (0%) |
| control: random pairs | 300 | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| candidate (final encoder), strongly confirmed | 36 | 0 (0%) | 0 (0%) | 1 (3%) | 9 (25%) | 2 (6%) | 3 (8%) |
| candidate (first encoder), strongly confirmed | 37 | 0 (0%) | 0 (0%) | 1 (3%) | 6 (16%) | 2 (5%) | 2 (5%) |

- Deposit transactions: 52364; 363 funded two or more of our wallets, the largest 46. Shared batches are common among wallets active at the same time, so only transactions exclusive to a pair count as a money link.
- Pairs with an exclusive deposit transaction (all groups, each pair once): 4 distinct pairs
- Coverage: token transfers involving the wallet were found in its deposit/withdrawal transactions for only 465 of 1389 wallets, so the funder and payee columns are close to empty by construction, not evidence of absence.

- Wallets with no deposit records (funded some other way, e.g. by trading or transfers we cannot see): 183 of 1389

# Wrap-up checks (no retraining)

## Which past orders should a wallet be compared against?
So far each wallet's reference was the plain mean of 8 windows spread evenly over its training period (median 85, 42, 32, 24, 17, 11, 6, 0 days before the held-out period starts). The table weights the same 8 windows towards the most recent ones. Test = last 5 held-out windows, 3936 wallets; the weighting is chosen on the validation windows (first 3).

| Method | all 8, equal weight (as before) | latest 4 | recent-weighted, x0.7 per step back | recent-weighted, x0.5 per step back | Chosen on validation | earliest 4 only |
|---|---|---|---|---|---|---|
| Histograms with a fitted metric (best hand-built) | 28.8% | 29.2% | 32.3% | 29.6% | **32.3%** (recent-weighted, x0.7 per step back) | 16.0% |
| pooled, temperature 0.1 (round 1 base) | 38.8% | 41.6% | 43.2% | 42.9% | **42.9%** (recent-weighted, x0.5 per step back) | 27.5% |
| pooled, temperature 0.05 | 42.4% | 44.4% | 46.5% | 45.8% | **45.8%** (recent-weighted, x0.5 per step back) | 30.0% |
| pooled, temperature 0.05, layer norm, cosine | 42.9% | 45.5% | 47.1% | 46.6% | **46.6%** (recent-weighted, x0.5 per step back) | 30.3% |
| pooled, temperature 0.05, cosine, 40,000 steps | 42.4% | 44.9% | 46.2% | 45.7% | **45.7%** (recent-weighted, x0.5 per step back) | 31.4% |
| attention x2, temperature 0.1 | 40.5% | 42.4% | 43.1% | 43.2% | **43.2%** (recent-weighted, x0.5 per step back) | 33.1% |
| attention x2, temperature 0.05, layer norm, cosine | 45.5% | 47.1% | 48.3% | 48.1% | **48.1%** (recent-weighted, x0.5 per step back) | 36.0% |
| FINAL: attention x2, temperature 0.05, layer norm, cosine, 40,000 steps | 45.0% | 46.4% | 47.3% | 47.4% | **47.4%** (recent-weighted, x0.5 per step back) | 38.4% |

- Final encoder, recent-weighted reference minus equal weights: +2.3 points (95% interval +1.8 to +2.9)
- Final encoder minus best hand-built method, both with their chosen reference: +15.1 points (95% interval +14.2 to +16.0)
- Final (attention) encoder minus pooled encoder with layer norm and cosine, equal weights: +2.1 points (95% interval +1.4 to +2.8)
- Final (attention) encoder minus pooled encoder with layer norm and cosine, both with their chosen reference: +0.8 points (95% interval +0.0 to +1.5)
- Final encoder, chosen reference, top-1 for each held-out window, earliest to latest: 72.8%, 64.4%, 59.6%, 55.8%, 51.9%, 47.3%, 43.0%, 38.8%
- If the query is the mean of all 8 held-out windows instead of a single window (final encoder, equal-weight reference): top-1 74.8%

## Does the embedding predict later results? Every saved encoder
Same protocol as before (inputs from the first 70% of a wallet's orders, targets from the last 30%, ridge regression, 5-fold, rank correlation; last column is the area under the ROC curve for being profitable later). Embedding only, equal-weight reference. 3936 wallets.

| Encoder | Test top-1 | Profit per share | Return on stake | 5-minute markout | Volume | Orders per day | Profitable later (AUC) |
|---|---|---|---|---|---|---|---|
| pooled, temperature 0.2 | 28.5% | 0.259 | 0.254 | 0.308 | 0.831 | 0.764 | 0.655 |
| pooled, temperature 0.1 (round 1 base) | 38.8% | 0.248 | 0.233 | 0.300 | 0.712 | 0.691 | 0.642 |
| pooled, temperature 0.05 | 42.4% | 0.239 | 0.242 | 0.306 | 0.830 | 0.783 | 0.653 |
| pooled, temperature 0.03 | 42.3% | 0.239 | 0.247 | 0.305 | 0.879 | 0.793 | 0.655 |
| pooled, temperature 0.02 | 42.2% | 0.250 | 0.244 | 0.306 | 0.873 | 0.798 | 0.656 |
| pooled, temperature 0.01 | 42.3% | 0.248 | 0.254 | 0.299 | 0.877 | 0.800 | 0.658 |
| pooled, temperature 0.05, layer norm, cosine | 42.9% | 0.235 | 0.243 | 0.283 | 0.837 | 0.782 | 0.648 |
| pooled, temperature 0.05, cosine, 40,000 steps | 42.4% | 0.236 | 0.244 | 0.281 | 0.822 | 0.752 | 0.649 |
| attention x2, temperature 0.1 | 40.5% | 0.214 | 0.200 | 0.238 | 0.605 | 0.440 | 0.629 |
| attention x2, temperature 0.05, layer norm, cosine | 45.5% | 0.226 | 0.248 | 0.268 | 0.795 | 0.735 | 0.646 |
| FINAL: attention x2, temperature 0.05, layer norm, cosine, 40,000 steps | 45.0% | 0.202 | 0.226 | 0.269 | 0.728 | 0.660 | 0.635 |

- Pooled encoders (8 runs): profit per share 0.235 to 0.259, return on stake 0.233 to 0.254, markout 0.281 to 0.308
- Attention encoders (3 runs): profit per share 0.202 to 0.226, return on stake 0.200 to 0.248, markout 0.238 to 0.269

# Round 4: seeds, how pairs are drawn, number of training wallets (layer norm, cosine, temperature 0.05, width 256, 15000 steps)

- Validation = first 3 held-out windows per wallet, test = last 5. "Recent-weighted" = the reference weights the 8 training-period windows x0.5 for every step back; "old reference" = only the earliest 4 of them.

## A. Random seeds (3936 wallets)

| Encoder | Run | Validation top-1 | Test top-1 | Test top-1, recent-weighted | Test top-1, old reference |
|---|---|---|---|---|---|
| pooled | earlier run (no fixed seed) | 56.1% | 42.9% | 46.6% | 30.3% |
| pooled | seed 1 | 56.1% | 43.3% | 46.8% | 30.6% |
| pooled | seed 2 | 55.9% | 42.6% | 46.5% | 29.8% |
| pooled | seed 3 | 56.2% | 43.0% | 46.7% | 30.3% |
| pooled | **mean ± sd of 4 runs** | **56.1 ± 0.1** | **42.9 ± 0.3** | **46.6 ± 0.1** | **30.3 ± 0.3** |
| attention | earlier run (no fixed seed) | 60.3% | 45.5% | 48.1% | 36.0% |
| attention | seed 1 | 60.6% | 45.4% | 48.1% | 36.1% |
| attention | seed 2 | 60.5% | 45.2% | 48.1% | 36.3% |
| attention | seed 3 | 60.1% | 45.5% | 47.7% | 36.4% |
| attention | **mean ± sd of 4 runs** | **60.4 ± 0.2** | **45.4 ± 0.1** | **48.0 ± 0.2** | **36.2 ± 0.2** |

- Attention minus pooled, means over runs: test +2.5 points (standard error 0.2); recent-weighted +1.4 (0.1); old reference +6.0 (0.2)
- Reading: a difference between two single runs that is smaller than about twice the sd above is not established.

## B. How the two windows of a training pair are drawn

| Encoder | Pairs | Median days between the two windows | Test top-1 | Recent-weighted | Old reference | First held-out window | Last held-out window | Test vs uniform (95% interval) | Old reference vs uniform |
|---|---|---|---|---|---|---|---|---|---|
| pooled | near | 1.3 | 39.4% | 44.2% | 25.9% | 57.1% | 32.2% | -3.9 (-4.5 to -3.2) | -4.8 (-5.4 to -4.2) |
| pooled | uniform | 7.4 | 43.3% | 46.8% | 30.6% | 61.1% | 36.2% | reference | reference |
| pooled | far | 29.6 | 39.3% | 41.1% | 30.1% | 58.4% | 31.8% | -4.0 (-4.7 to -3.3) | -0.5 (-1.2 to +0.2) |
| attention | near | 1.3 | 41.6% | 46.4% | 28.2% | 59.7% | 33.9% | -3.7 (-4.5 to -3.0) | -8.0 (-8.8 to -7.2) |
| attention | uniform | 7.4 | 45.4% | 48.1% | 36.1% | 66.5% | 37.6% | reference | reference |
| attention | far | 29.6 | 42.3% | 43.6% | 37.0% | 63.5% | 34.2% | -3.1 (-3.8 to -2.4) | +0.9 (+0.2 to +1.6) |

## C. Number of training wallets, tested on 936 wallets none of these encoders saw (chance top-1 0.11%)

| Method | Training wallets | Validation top-1 | Test top-1 | Test top-1, recent-weighted |
|---|---|---|---|---|
| Histograms with a fitted metric (metric fitted on the other 3000 wallets) | none | 54.4% | 42.3% | 45.6% |
| pooled | 750 | 56.4% | 46.0% | 49.3% |
| pooled | 1500 | 62.7% | 52.1% | 54.4% |
| pooled | 3000 | 65.9% | 54.4% | 58.1% |
| pooled, for comparison: trained on all 3936 wallets including these | 3936 | 71.8% | 59.1% | 62.7% |
| pooled: 3,000 minus 1,500 training wallets, test (95% interval) | | | +2.4 (+1.2 to +3.6) | +3.8 (+2.4 to +5.1) |
| attention | 750 | 54.8% | 44.3% | 47.0% |
| attention | 1500 | 60.5% | 49.6% | 52.6% |
| attention | 3000 | 65.3% | 52.9% | 55.5% |
| attention, for comparison: trained on all 3936 wallets including these | 3936 | 74.8% | 60.9% | 63.6% |
| attention: 3,000 minus 1,500 training wallets, test (95% interval) | | | +3.4 (+1.8 to +4.9) | +2.8 (+1.4 to +4.4) |

# Window length and market category (final configuration; 3638 wallets with at least 900 orders) (width 256; 15000 steps unless stated; best validation weights kept)

- Validation = the first 3 held-out windows per wallet, test = the last 5, among 3638 wallets
- The last column compares test accuracy with the reference model (95% interval, resampling wallets)

| Model | Parameters | Best step | Validation top-1 | Test top-1 | Test top-10 | Test top-1 at the final step | Test top-1 vs reference |
|---|---|---|---|---|---|---|---|
| window 16 | 1460768 | 15000 | 37.7% | 27.1% | 59.7% | 27.1% | -19.7 (-20.6 to -18.8) |
| window 32 | 1460768 | 15000 | 52.3% | 38.0% | 70.8% | 38.0% | -8.8 (-9.6 to -8.1) |
| window 64 | 1460768 | 15000 | 62.1% | 46.8% | 77.6% | 46.8% | reference |
| window 64 + market category | 1462816 | 15000 | 65.8% | 49.5% | 79.2% | 49.5% | +2.6 (+1.9 to +3.4) |
| window 128 | 1460768 | 15000 | 68.4% | 54.0% | 81.1% | 54.0% | +7.2 (+6.5 to +8.0) |
| window 128 + market category | 1462816 | 13000 | 70.6% | 55.4% | 81.9% | 55.4% | +8.6 (+7.7 to +9.4) |
| window 256 | 1460768 | 11000 | 69.9% | 57.7% | 82.3% | 57.6% | +10.8 (+9.9 to +11.7) |

# Is the gain from longer windows just more orders? (attention encoder, 3638 wallets with at least 900 orders)

The 64-order encoder is given the same orders as the longer models, cut into consecutive 64-order pieces whose embeddings are averaged (queries and references alike). Test = last 5 held-out windows.

| Orders per query | Encoder trained on windows of that length | 64-order encoder, pieces averaged | Difference, test (95% interval) | Validation: trained / averaged |
|---|---|---|---|---|
| 64 | 46.8% | 46.8% | same model | 62.1% / 62.1% |
| 128 | 54.0% | 56.2% | -2.2 (-2.9 to -1.4) | 68.4% / 70.9% |
| 256 | 57.7% | 62.6% | -4.9 (-5.7 to -4.1) | 69.9% / 75.0% |

# Round 5: market category as an input, pooled against attention (64-order windows, layer norm, cosine, temperature 0.05, 15000 steps, seed 1)

## A. All 3936 wallets (test = last 5 held-out windows)

| Encoder | Market category | Validation top-1 | Test top-1 | Test top-1, recent-weighted |
|---|---|---|---|---|
| pooled | no | 56.1% | 43.3% | 46.8% |
| pooled | yes | 59.4% | 45.3% | 48.9% |
| attention | no | 60.6% | 45.4% | 48.1% |
| attention | yes | 63.5% | 47.9% | 50.4% |
- pooled, with category minus without: test +2.0 (+1.3 to +2.7); recent-weighted +2.2 (+1.4 to +2.9)
- attention, with category minus without: test +2.6 (+1.9 to +3.3); recent-weighted +2.3 (+1.5 to +3.1)
- With category, attention minus pooled: test +2.6 (+1.9 to +3.3); recent-weighted +1.5 (+0.8 to +2.2)

## B. The 936 wallets held out of training (encoders trained on the other 3,000)

| Encoder | Market category | Never saw these wallets: test top-1 | recent-weighted | Trained on them too: test top-1 | recent-weighted |
|---|---|---|---|---|---|
| pooled | no | 54.4% | 58.1% | 59.1% | 62.7% |
| pooled | yes | 55.4% | 58.8% | 60.9% | 64.2% |
| attention | no | 52.9% | 55.5% | 60.9% | 63.6% |
| attention | yes | 54.6% | 58.2% | 62.7% | 64.2% |
- With category, never saw these wallets, attention minus pooled: test -0.9 (-2.2 to +0.5); recent-weighted -0.6 (-1.9 to +0.9)
- pooled, never saw these wallets, with category minus without: test +1.0 (-0.4 to +2.4)
- attention, never saw these wallets, with category minus without: test +1.6 (+0.0 to +3.2)

## C. More orders per query: consecutive 64-order pieces averaged (3638 wallets with at least 900 orders; test top-1, equal-weight reference)

| Method | 64 orders | 128 orders | 256 orders |
|---|---|---|---|
| Histograms with a fitted metric, computed over the whole query | 29.5% | 39.1% | 46.1% |
| pooled encoder | 43.6% | 52.2% | 58.9% |
| pooled encoder, with category | 45.8% | 54.3% | 60.6% |
| attention encoder | 46.3% | 55.9% | 62.5% |
| attention encoder, with category | 48.8% | 57.1% | 63.6% |
- For reference, attention encoders trained on whole windows of that length (round 3): 46.8% / 54.0% / 57.7%; with category 49.5% / 55.4% / not run
