# XAUUSD Intraday — Does Machine Learning Actually Help? Five Phases Answering No

A five-phase research programme on intraday gold (XAUUSD), built to settle one
question empirically rather than assume it: **does adding machine learning to a
working classical strategy improve it?**

It does not. The best configuration in this repository is **classical, ungated and
has no learned component at all** — and the ML and deep-learning layers each fail,
independently, in the same specific way.

[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Best](https://img.shields.io/badge/best-classical%20·%20Sharpe%201.72-success.svg)](#the-result)
[![Strategies tested](https://img.shields.io/badge/literature%20strategies-27-informational.svg)](#phase-5--27-published-strategies-replicated)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## The result

| Configuration | Trades | Hit | avg R | Return | Max DD | Sharpe |
|---|---:|---:|---:|---:|---:|---:|
| **Phase 2 classical, ungated** | 219 | 53.9% | +0.148 | **+17.24%** | **−3.53%** | **1.72** |
| Phase 2 ∩ XGBoost | 135 | 53.3% | +0.148 | +10.30% | −5.88% | 1.32 |
| Phase 2 ∩ Random Forest | 148 | 54.1% | +0.135 | +10.23% | −4.43% | 1.26 |
| Phase 2 ∩ LightGBM | 122 | 52.5% | +0.099 | +6.07% | −7.05% | 0.85 |
| Phase 2 ∩ Logistic | 83 | 48.2% | +0.037 | +1.44% | −3.20% | 0.26 |

**Every machine-learning variant makes the strategy worse**, on return *and* on
drawdown. 2025-08-04 → 2026-10-29, identical engine, identical bar span,
out-of-fold predictions only.

<p align="center"><img src="figures/phase4_ml_gating_comparison.png" width="880" alt="Equity curves comparing the ungated classical gold strategy against four machine-learning gated variants, all of which underperform"></p>

### Why — and the part worth reading

An earlier phase appeared to show the opposite. Gating **Phase 3** with a random
forest lifted it from +2.63% / Sharpe 0.55 to **+7.10% / Sharpe 2.01**. That looks
like ML adding alpha. It is not.

Phase 3's candidate pool was **37,167 longs against 683 shorts**. It had quietly
degenerated into a one-sided long-gold bet during a gold bull market. Phase 2's
pool is **8,251 longs against 7,544 shorts** — a genuinely two-sided strategy.

> The ML gate was not adding alpha to Phase 3. It was **undoing Phase 3's
> degeneracy** — learning to suppress the worst of a broken signal. Applied to a
> healthy signal, the same filter removes more good trades than bad, because an
> AUC of 0.53 is simply not enough edge to filter on.

That diagnosis is the single most useful thing in this repository. An ML layer that
improves a broken strategy and damages a working one is not a model problem — it is
a measurement problem, and most published "ML improves X" results never check which
of the two they are looking at.

### The model could never have worked, and the diagnostics said so

<p align="center"><img src="figures/phase4_ml_diagnostics.png" width="960" alt="Three diagnostic panels: out-of-fold win probability distributions for winners and losers almost entirely overlapping, a flat XGBoost gain-importance profile, and out-of-fold AUC by fold between 0.50 and 0.55"></p>

| Dataset | Best AUC | Reading |
|---|---:|---|
| Meta-label on Phase-3 events | 0.536 (rf) | Thin but above random |
| Meta-label on Phase-2 events | 0.528 (rf) | Thin but above random |
| Raw direction | 0.538 (rf) | Gold direction is barely learnable |

- **Winner and loser probability distributions almost completely overlap.**
- **Gain importance is flat** — the top feature carries 3.8% of total gain, and the
  leaders are `atr14`, `atr_pct`, `bars_since_sess`, `tod_cos`: volatility and
  calendar, *not* the alpha signals.
- **Fold 4, the most recent period, collapses to ≈0.50 AUC for every model.** The
  edge is not stable in time.

One result worth keeping: the **strict** feature set (AUC 0.5355) slightly *beat*
the full set that included full-sample-fitted regime columns (0.5333). So the HMM
features were not smuggling in leakage-driven alpha — a clean bill of health for
the earlier phase's integrity, obtained by testing for it rather than asserting it.

### Deep learning fails the same way

A Deep Momentum Network — LSTM(32) → dropout 0.3 → tanh position in [−1,1], trained
on **negative annualised Sharpe** rather than MSE, with 78-bar embargo and expanding
folds:

| Fold | Test Sharpe | Buy & hold | Mean position |
|---|---:|---:|---:|
| 0 | **−2.01** | +0.14 | +0.380 |
| 1 | +0.37 | +1.95 | +0.626 |
| 2 | +0.81 | +0.21 | +0.549 |
| 3 | **−1.66** | −0.57 | +0.048 |
| 4 | **−0.82** | −0.33 | +0.738 |
| **mean** | **−0.66** | **+0.28** | — |

Positive in 2 of 5 folds, worse than buy-and-hold on average, and — look at the
mean-position column — it **rediscovered a long-only bias**, exactly the failure
mode that broke Phase 3.

Training on Sharpe instead of price error was the right design choice, taken
directly from Lim/Zohren/Roberts, and it still did not rescue the result.

### What the literature predicted

The design followed what 48 papers actually say about *gold specifically*, rather
than what is fashionable:

| Method | Mentions | Gold-specific evidence |
|---|---:|---|
| LSTM | 94 | **Poor at gold direction** — "about half of the forecasts are in the wrong trend" |
| XGBoost | 15 | **Best supported** — 75.14% train / 58.66% test directional accuracy on gold |
| Reinforcement learning | 26 | Deferred to Phase 5 |

So XGBoost-family was made primary and LSTM secondary — against the citation count,
in line with the evidence. The outcome vindicated the reasoning and still rejected
the layer.

---

## Phase 5 — 27 published strategies replicated

Fourteen scripts (`s01`–`s14`) implementing strategies from the literature on the
same XAUUSD data, 346 days, with bootstrap Sharpe confidence intervals and a
first-half / second-half split.

<p align="center"><img src="figures/phase5_all_strategies.png" width="960" alt="Equity curves for all 27 replicated literature strategies on XAUUSD over 346 days"></p>

| Strategy | CAGR | Sharpe | 95% CI | Max DD | 1st half | 2nd half |
|---|---:|---:|---|---:|---:|---:|
| **h1 slow-momentum × cubic** | **21.1%** | **2.40** | **[1.26, 3.46]** | **−2.7%** | 2.68 | 2.13 |
| s03 HMM + side info | 33.3% | 1.25 | [−0.36, 2.79] | −19.3% | 2.31 | 0.13 |
| s01 flow-to-flow long only | 11.7% | 1.34 | [0.03, 2.97] | −7.9% | 2.37 | −1.58 |
| s02 TSMOM | 18.5% | 1.17 | [−0.30, 2.43] | −16.0% | 2.20 | 0.16 |
| s08 DMN LSTM | 4.3% | 0.95 | [−0.84, 2.53] | −5.7% | 2.90 | −1.85 |
| **Buy & hold** | 11.5% | 0.55 | [−0.60, 2.16] | −28.4% | 2.72 | −1.67 |
| s07 XGBoost trend | −5.3% | −0.39 | [−1.94, 1.14] | −14.7% | 0.54 | −1.51 |
| s09 RL positional | −0.4% | 0.03 | [−1.41, 1.72] | −20.8% | 2.73 | −3.00 |
| s06 OU + tVaR gate | −24.7% | **−1.90** | **[−3.08, −0.57]** | −37.1% | −2.53 | −0.95 |

**Of 27 strategies, only two have a Sharpe confidence interval that excludes zero** —
and only one does so with room to spare. `h1_slowmom_x_cubic` is a hybrid of two
*simple* components, and it is the only strategy that is strongly positive in both
halves of the sample. Every reinforcement-learning, XGBoost and LSTM variant is
either negative or indistinguishable from noise.

One strategy is *significantly bad*: the OU + tVaR gate at Sharpe −1.90 with a
confidence interval entirely below zero. Reporting that is as informative as
reporting the winner.

### The online learner

<p align="center"><img src="figures/phase5_h1_online_learner.png" width="900" alt="H1 hybrid strategy with and without an online learner across train, test and validation splits"></p>

| | Overall return | Overall Sharpe | TRAIN | TEST | VAL |
|---|---:|---:|---:|---:|---:|
| H1 control | +30.1% | 2.40 | 2.16 | 2.67 | 2.79 |
| **H1 + online learner** | **+43.0%** | **2.72** | 2.36 | **3.54** | **3.05** |

Positive in all three splits for both, with the learner ahead in each. This is the
one place in the repository where a learned layer improves on the classical
baseline — on a signal that was already working, which is consistent with
everything above.

A regime-switching layer (`s13`) was also tested and is reported with its failure
visible: the HMM-selected strategy in the `hiVol|trending` state scored **8.06 in
training and −2.56 later**. The switch table is committed in full.

---

## The five phases

| Phase | Files | What it does |
|---|---|---|
| **1** | `phase1_ingest.py` | Tick and M1 ingestion, M1/M5/M15/H1 bar construction, data quality report |
| **2** | `phase2a_features` → `phase2e_oos` | Classical signal ensemble, grid-searched weights, Gaussian HMM regime, walk-forward, out-of-sample block |
| **3** | `phase3_features` / `_strategy` / `_walkforward` | Extended feature set — **degenerated to one-sided, see above** |
| **4** | `phase4_labels` / `_ml` / `_dmn` / `_brain` / `_memory` | Triple-barrier meta-labelling, four ML models, Deep Momentum Network, online brain |
| **4b** | `phase4b_online_brain.py` | Trade-by-trade online learner |
| **5** | `phase5_literature/s01`–`s14` | 27 strategies from 48 papers, bootstrap CIs, hybrids, regime switching, live sizing |

### Leakage controls

The ones most papers skip, applied throughout Phase 4:

- **Purging** — training events whose barrier horizon overlaps a test block are dropped
- **Embargo** — 78 bars (one trading day) after each test block
- **Expanding window**, 5 folds, test always later than train
- **Threshold chosen on the training fold only**, never on the test fold
- **Feature audit** — `ML_FEATURES_STRICT` excludes every column fitted on the full
  sample or the first half; headline numbers use the strict set
- Labels come from a `triple_barrier()` that **replicates the live engine's exit
  logic bar-for-bar** — same stop and target multiples, same intrabar touch order,
  same 2× spread cost — so `y=1` means "this trade made money in the live engine",
  not an abstract label

---

## Reproduce

```bash
git clone https://github.com/masa12012004/gold-strategy-validation.git
cd gold-strategy-validation
pip install -r requirements.txt

python phase1_ingest.py            # tick/M1 -> M1,M5,M15,H1 parquet
python phase2a_features.py && python phase2b_signals.py
python phase2c_strategy.py && python phase2d_walkforward.py && python phase2e_oos.py
python phase4_labels.py && python phase4_ml.py      # the meta-label experiment
python phase4_dmn.py                                 # Deep Momentum Network
cd phase5_literature && python s01_f2f.py            # ... through s14_live_sizing.py
python s11_report.py                                 # rebuilds results/SUMMARY.*
```

**Price data is not redistributed here.** Phase 1 expects HistData XAUUSD M1 CSVs
and tick ZIPs in `input_Data/`; everything downstream reads the parquet files it
builds. `results/phase4/ingest_report.txt` records the exact bar counts and
coverage of the study sample so a replication can be compared against it.

Live MT5 execution scripts are deliberately **not** published.

---

## Limitations

1. **Fifteen months and 73–219 trades.** The headline Sharpe of 1.72 rests on a
   short, single-regime sample of a strongly trending gold market. Phase 5's 346
   days is no better.
2. **Phase 2's weights were brute-force grid searched**, and **no deflated Sharpe
   is reported for that search.** This is the most important missing number in the
   repository — the Phase 5 strategies have bootstrap CIs, and Phase 2 does not.
3. **Phase 5 CIs are wide.** Even the winner's [1.26, 3.46] spans a factor of
   nearly three, on 346 days.
4. **h1_slowmom_x_cubic was selected after seeing all 27 results.** Its
   both-halves consistency is reassuring, but the selection itself is not
   out-of-sample, and 27 trials deserve a formal deflation that is not applied here.
5. **Spread and slippage** are modelled at 2× spread on the barrier; real intraday
   gold fills in fast markets are worse.
6. **Requires MT5 running continuously** on a leveraged instrument for any live
   use — an operational risk the backtest cannot represent.

### What I would check first, as a reviewer

**(a)** A deflated Sharpe for Phase 2's weight grid — limitation 2 is the gap
between "this worked" and "this is validated", and it is the same correction Phase
5 already applies to itself. **(b)** Whether `h1_slowmom_x_cubic` survives a
proper best-of-27 deflation; its CI low of 1.26 is comfortable enough that it
plausibly does, which would make it the strongest claim here. **(c)** Whether the
Phase 3 degeneracy diagnosis generalises — if a long/short imbalance ratio is
checked routinely, several published "ML improves X" results would be worth
re-examining.

---

## Repository layout

```
.
├── phase1_ingest.py              tick/M1 ingestion, bar construction
├── phase2*.py                    classical ensemble, HMM regime, walk-forward
├── phase3*.py                    extended features (degenerate — kept as evidence)
├── phase4*.py                    meta-labelling, 4 ML models, DMN, online brain
├── phase5_literature/
│   └── s01_f2f.py … s14_live_sizing.py    27 replicated strategies + hybrids
├── docs/
│   └── PHASE4_METHODOLOGY.md     the full "does ML help" analysis
├── results/
│   ├── phase4/                   AUCs, gating comparisons, DMN report, parameters
│   └── phase5/                   SUMMARY.csv/txt, online learner, regime switch
└── figures/                      every figure above
```

## References

Lim, Zohren & Roberts — *Enhancing Time Series Momentum Strategies Using Deep
Neural Networks* (Deep Momentum Networks, Sharpe-ratio loss).
López de Prado — triple-barrier labelling, meta-labelling, purging and embargo.
The TATS framework for pairing a classical forecaster with a learned trend
predictor. Full method notes in [`docs/PHASE4_METHODOLOGY.md`](docs/PHASE4_METHODOLOGY.md).

## License

MIT — see [LICENSE](LICENSE).

**Not investment advice.** Short sample, single regime, and the limitations above.
Live execution scripts are not published.
