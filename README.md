# Behavioural fingerprints of Polymarket traders

Code for the CS230 final project "Behavioural Fingerprints of Polymarket Traders: Self-Supervised Wallet
Embeddings" (Shen Wang, Stanford, Fall 2026).

A window of 64 consecutive orders from one wallet is mapped to a 32-dimensional embedding by a
permutation-invariant encoder trained with a contrastive (InfoNCE) loss: two windows of the same wallet are
pulled together, windows of different wallets are pushed apart. A held-out window is then identified by the
closest stored reference embedding among 3,936 wallets.

`results.md` holds every table the report draws on, in the order the experiments were run.

## Data

The data are not in this repository. They are public records from Polymarket's Gamma (markets) and Data
(trades, activity) APIs and from public Polygon nodes. The collection scripts use the standard library only,
need no account or key, and can be interrupted and rerun. They write to the working directory:

| Script | Writes | Content |
|---|---|---|
| `collect.py` | `data2/` | market sample: every trade in about 2,000 resolved binary markets, sampled evenly by month |
| `collect_wallets.py` | `data3/` | wallet histories: recent trades in all markets of the wallets in `wallets.csv`, and the outcomes of those markets |
| `collect_funding.py` | `data4/` | deposit and withdrawal records of the wallets in `funding_pairs.csv`, for the funding check |

Because the pulls take the most recent trades at the time they run, a new collection will not reproduce the
report's dataset exactly.

From these, `build_dataset.py`, `build_dataset2.py` and `build_categories.py` create the arrays the other
scripts read (`nn_data*.npz`, `hist_cache.npz`, `market_category.npz`). Checkpoints and embeddings go to
`ckpt3/`. No wallet addresses are stored in this repository.

## Requirements

Python 3.10 or later with the packages in `requirements.txt`. Training uses an Apple-silicon GPU (MPS) or CUDA
when available, otherwise the CPU.

## Where each part of the report comes from

| Report | Scripts |
|---|---|
| Preliminary study (Introduction): past profit does not persist; wallet history does not improve a price-move model | `prelim.py`, `prelim2.py`; `build_dataset.py`, `build_dataset2.py`, `train2.py`, `report2.py` |
| Dataset: collection | `collect.py`, `collect_wallets.py`, `collect_funding.py` |
| Dataset: wallet selection, orders, features, market categories, statistics | `select_wallets.py`, `build_dataset2.py`, `build_categories.py`, `wallet_types.py` (class `Hist`), `report_extras.py stats` |
| Encoders E1 (GRU), E2 (pooled), E3 (attention); loss; pair sampling | `wallet_types.py` (E1 and the first pooled encoder), `wallet_sweep2.py` (`Encoder2`: E2 and E3), `wallet_round4.py` (`pair_offsets`) |
| Hand-built baselines B1 and B2, LDA distance | `wallet_tests.py` |
| Table 1: main result | `wallet_final.py baselines`, `wallet_wrapup.py` (recent weights), `wallet_round4.py` (seeds) |
| Table 2: order of trades | `wallet_arch.py` |
| Table 2: width, GRU against pooled | `wallet_sweep.py --long` |
| Table 2: temperature, depth, dropout, batch size, normalisation, schedule, attention, steps, window length | `wallet_sweep2.py` (`train`, `--round2`, `--round3`) |
| Table 2: positive pairs; seeds; number of training wallets (Figure 1b) | `wallet_round4.py` |
| Table 2: 64-order pieces averaged against longer windows | `wallet_window_check.py` |
| Table 2 and Appendix: market category; more orders per query for each encoder | `wallet_round5.py` |
| Drift and reference weights (Figure 1a) | `wallet_wrapup.py`, `wallet_round4.py` |
| Unseen wallets | `wallet_round4.py`, `wallet_round5.py`, `wallet_final.py unseen` |
| Linking wallets and the split-wallet check | `wallet_final.py linking`, `wallet_final.py split` (use `wallet_dig.py`, `wallet_tests2.py`) |
| On-chain funding check | `make_funding_pairs.py`, `analyze_funding.py` |
| Predicting later profit | `wallet_wrapup.py`, `wallet_final.py downstream` (uses `wallet_tests2.py`) |
| Overlap of held-out windows (Limitations) | `report_extras.py overlap` |
| Figure 1 | `report_extras.py figure`, then `make_figures.py` |

## Order of running

```
python3 collect.py                        # market sample -> data2/
python3 select_wallets.py data2           # the 4,000 most active wallets of the market sample -> wallets.csv
python3 collect_wallets.py                # their trade histories -> data3/
python3 build_dataset.py data2            # market-sample orders
python3 build_dataset2.py                 # wallet histories -> hist_cache.npz
python3 build_categories.py               # market categories
python3 prelim2.py data2                  # preliminary study: does past profit persist?
for m in mlp_ctx mlp_thin mlp_full gru_full; do python3 train2.py --model $m --seconds 900; done
python3 report2.py                        # preliminary study: price-move model with and without wallet history

python3 wallet_types.py train --arch gru  --max-steps 8683      # E1
python3 wallet_types.py train --arch pool --max-steps 8683      # first pooled encoder
python3 wallet_arch.py                                          # does the order of trades matter?
python3 wallet_sweep.py train --long  && python3 wallet_sweep.py report --long
python3 wallet_sweep2.py train          && python3 wallet_sweep2.py report
python3 wallet_sweep2.py train --round2 && python3 wallet_sweep2.py report --round2
python3 wallet_sweep2.py train --round2 --unseen
python3 wallet_final.py embed
python3 wallet_final.py baselines
python3 wallet_final.py linking
python3 wallet_final.py split --mode order
python3 wallet_final.py split --mode market
python3 wallet_final.py downstream
python3 wallet_final.py unseen
python3 make_funding_pairs.py           # pairs to check -> funding_pairs.csv
python3 collect_funding.py --check      # quick test of the data sources
python3 collect_funding.py              # funding records -> data4/
python3 analyze_funding.py
python3 wallet_sweep2.py train --round3 && python3 wallet_sweep2.py report --round3
python3 wallet_wrapup.py
python3 wallet_round4.py train          && python3 wallet_round4.py report
python3 wallet_window_check.py
python3 wallet_round5.py train          && python3 wallet_round5.py report
python3 report_extras.py stats
python3 report_extras.py overlap
python3 report_extras.py figure         && python3 make_figures.py
```

Training runs are resumable: rerunning a command continues from the last saved checkpoint. Each report command
appends its tables to `results.md`.
