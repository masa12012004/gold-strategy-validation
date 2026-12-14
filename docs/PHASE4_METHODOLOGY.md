# Phase 4 — Machine Learning / Deep Learning layer

## Answer to "was there ML in Phase 2/3?"

**No.** Phases 2 and 3 are entirely classical. The only component that involves any
fitting-by-iteration is the Gaussian HMM (`hmmlearn`, Baum–Welch EM), which is
unsupervised density estimation, not a predictive model. There is no supervised
learner, no gradient boosting and no neural network anywhere in the Phase 2/3
live path. Signal weights were chosen by brute-force grid search, not learned.

## What the literature actually said

| Method | Mentions in the 48 PDFs | What the gold-specific evidence says |
|---|---|---|
| LSTM | 94 | **Poor at gold direction.** TATS paper: LSTM and Bi-LSTM on daily gold had "TD accuracy close to 50% ... about half of the forecasts are in the wrong trend". NIFTY paper: "the LSTM model underperformed" EGARCH. FX paper warns of "the inconsistency of the LSTM model". |
| Reinforcement learning | 26 | PPO actor-critic, MLP 128/64, lr 1e-4, γ=1. Deferred — see Phase 5. |
| XGBoost | 15 | **Best supported for gold.** TATS tested it directly on gold: 75.14% train / 58.66% test directional accuracy, best of every model tried, and then used it as the trend predictor inside TATS. Macro paper made it the workhorse over a logistic baseline. |
| Random forest | 13 | Fischer & Krauss benchmark. |
| Attention / Transformer | 13 / 4 | CNN1D-LSTM-Attention for FX. Not gold. |

Two design decisions follow directly:

1. **XGBoost-family as primary, not LSTM.** The gold evidence is explicit.
2. **If an LSTM is used, train it on Sharpe, not MSE.** Every LSTM failure above
   came from minimising price error, which is nearly unrelated to making money.
   Lim/Zohren/Roberts' Deep Momentum Networks optimise the Sharpe ratio of the
   signal directly; that is what `phase4_dmn.py` implements.

## Architecture: meta-labelling, mirroring TATS

TATS pairs a *classical value forecaster* with a *learned trend predictor*. Our
analogue: Argos (classical) proposes the trade and its direction; the ML only
decides **whether to take it**. The model can never flip a correct signal into a
wrong one — it is a veto, not a forecaster. This is the lower-variance problem
and the one the gold literature supports.

Labels come from `triple_barrier()`, which replicates `run_backtest`'s exit logic
bar-for-bar (same stop/target multiples, same intrabar touch order, same 2× spread
cost), so `y=1` means exactly "this trade made money in the live engine".

## Leakage controls (which most of the papers skip)

- **Purging** — training events whose barrier horizon overlaps the test block are dropped.
- **Embargo** — 78 bars (one trading day) after each test block.
- **Expanding window**, 5 folds, test always later than train.
- **Threshold chosen on the training fold only**, never on the test fold.
- **Feature audit** — `ML_FEATURES_STRICT` excludes every column fitted on the full
  sample or the first half (HMM posteriors, diurnal σ_u, deflated signals,
  month_prior). Headline numbers use the strict set.

## Results

### Can the model predict anything?

| Dataset | Best AUC | Interpretation |
|---|---|---|
| META on Phase-3 events | 0.536 (rf) | Thin but above random |
| META on Phase-2 events | 0.528 (rf) | Thin but above random |
| DIR (raw direction) | 0.538 (rf) | Confirms the literature: gold direction is barely learnable |

Strict features (0.5355) slightly **beat** the full set including the
full-sample-fitted regime columns (0.5333) — so Phase 3's HMM features were not
smuggling in leakage-driven alpha. Good news for Phase 3's integrity.

The diagnostics plot tells the real story: winner and loser probability
distributions almost completely overlap, and XGBoost gain importance is flat —
the top feature carries 3.8% of total gain, and the leaders are `atr14`,
`atr_pct`, `bars_since_sess`, `tod_cos` (volatility and calendar), not the alpha
signals. **Fold 4, the most recent period, collapses to ~0.50 AUC for every
model.** The edge is not stable in time.

### Does it improve the strategy? (the only test that counts)

All variants run through the identical engine, on the identical bar span
(2025-08-04 → 2026-10-29), using out-of-fold predictions only.

**Gating Phase 3** — ML helps:

| Variant | Trades | Hit | avg R | Return | Max DD | Sharpe |
|---|---|---|---|---|---|---|
| argos_raw (control) | 134 | 56.7% | +0.04 | +2.63% | −3.93% | 0.55 |
| **argos ∩ rf** | 94 | 60.6% | +0.148 | **+7.10%** | **−2.30%** | **2.01** |
| argos ∩ lgbm | 93 | 61.3% | +0.084 | +3.90% | −3.24% | 1.10 |
| argos ∩ logit | 63 | 58.7% | +0.068 | +2.13% | −2.32% | 0.92 |
| argos ∩ xgb | 91 | 58.2% | +0.033 | +1.44% | −2.34% | 0.40 |

**Gating Phase 2** — ML hurts:

| Variant | Trades | Hit | avg R | Return | Max DD | Sharpe |
|---|---|---|---|---|---|---|
| **argos_raw (control)** | 219 | 53.9% | +0.148 | **+17.24%** | **−3.53%** | **1.72** |
| argos ∩ xgb | 135 | 53.3% | +0.148 | +10.30% | −5.88% | 1.32 |
| argos ∩ rf | 148 | 54.1% | +0.135 | +10.23% | −4.43% | 1.26 |
| argos ∩ lgbm | 122 | 52.5% | +0.099 | +6.07% | −7.05% | 0.85 |
| argos ∩ logit | 83 | 48.2% | +0.037 | +1.44% | −3.20% | 0.26 |

Every ML variant makes Phase 2 **worse**, on return and on drawdown.

### Why the contradiction — and what it really means

Phase 3's candidate pool is **37,167 longs vs 683 shorts**. It had degenerated
into a one-sided long-gold bet in a gold bull market. Phase 2's pool is
**8,251 longs vs 7,544 shorts** — a genuine two-sided strategy.

So the ML gate was not adding alpha to Phase 3. It was *undoing Phase 3's
degeneracy* — learning to suppress the worst of a broken signal. Applied to a
healthy signal (Phase 2), the same filter removes more good trades than bad,
because an AUC of 0.53 is simply not enough edge to filter on.

**The ML layer is not justified by this evidence.** Phase 2 classical, ungated,
remains the best strategy at +17.24% / −3.53% DD / Sharpe 1.72 on this span.
The deep learning layer below reaches the same verdict independently, and fails
in the *same specific way* Phase 3 did — by collapsing into a long-only bet.

### Deep learning: the Deep Momentum Network

LSTM(32 hidden) → dropout 0.3 → tanh position in [−1,1], loss = negative
annualised Sharpe of `w_t · r_{t+1}` minus 1.5bp turnover cost. Sequences of 32
bars, expanding folds, 78-bar embargo, features standardised on the training
block only, early stopping on a validation tail carved out of training.

| Fold | Train | Val Sharpe | **Test Sharpe** | Buy & hold | mean pos | \|pos\| | Turnover |
|---|---|---|---|---|---|---|---|
| 0 | 18,297 | +1.25 | **−2.01** | +0.14 | +0.380 | 0.382 | 0.030 |
| 1 | 36,660 | +0.88 | **+0.37** | +1.95 | +0.626 | 0.674 | 0.032 |
| 2 | 55,024 | +1.63 | **+0.81** | +0.21 | +0.549 | 0.719 | 0.031 |
| 3 | 73,388 | +2.36 | **−1.66** | −0.57 | +0.048 | 0.517 | 0.054 |
| 4 | 91,752 | −1.56 | **−0.82** | −0.33 | +0.738 | 0.738 | 0.012 |

**Mean test Sharpe −0.664 vs buy-and-hold +0.277. Only 2 of 5 folds positive.**

Three things are visible and all three are damning:

1. **Textbook overfitting.** Validation Sharpe is strongly positive in four of
   five folds (up to +2.36) while test Sharpe is negative. Fold 3 goes +2.36 →
   −1.66. Early stopping on a validation tail did not prevent it; the net is
   memorising the training block.
2. **It rediscovered the long bias.** `mean_pos` is positive in every fold
   (+0.05 to +0.74). In folds 1 and 4, `mean_pos ≈ |pos|`, meaning the position
   is essentially *always long*. Fold 4 is the extreme: mean +0.738, abs +0.738,
   turnover 0.012 — it collapsed to a near-constant long holding and stopped
   trading at all. It lost money anyway because gold fell in that block.
3. **It loses to buy-and-hold.** A model that converges on "hold gold" and then
   underperforms holding gold is worse than useless.

This reproduces the gold literature exactly. TATS found LSTM trend accuracy near
50% on gold; switching the objective to Sharpe (the fix the DMN paper proposes)
did not rescue it here. The constraint is the data, not the loss function.

### Caveats on the one good number

`argos ∩ rf` on Phase 3 at +7.10% sits at the top of a wide spread (+1.44% to
+7.10%) across four models with near-identical trade counts and near-identical
AUC. On ~90 trades that spread is model-selection noise. Picking rf because it
won is selection bias. The *robust* part of that block is that all four models
improved max DD (−2.3% to −3.2% vs −3.93%) and raised hit rate — the return
figure is not reliable.

## Files

| File | Purpose |
|---|---|
| `phase4_features.py` | Feature set definition, causal derived features, leakage audit |
| `phase4_labels.py` | Triple-barrier + meta-labels replicating the engine. `python phase4_labels.py {p2,p3}` |
| `phase4_ml.py` | logit / rf / xgb / lgbm with purged expanding CV. `python phase4_ml.py {p2,p3}` |
| `phase4_dmn.py` | LSTM Deep Momentum Network, Sharpe-ratio loss |
| `phase4_backtest.py` | Runs every variant through the live engine. `python phase4_backtest.py {p2,p3}` |
| `phase4_plots.py` | Equity comparison + ML diagnostics |

## Steps 1-4 applied: the memory-conditioned brain

### Step 1 — fix the long bias. Result: Phase 3 is a dead end.

Per-signal diagnostic on the Phase-3 weight set `{A:0.25, B:0.10, F:0.10}`:

| Signal | Fire rate | Long% | Short% |
|---|---|---|---|
| A (drift-burst fade) | **0.00%** | — | — |
| B (OU/VWAP fade) | 1.78% | 51.3 | 48.7 |
| D (cubic) | 99.98% | 54.8 | 45.2 |
| F (month prior) | **100.00%** | 59.2 | 40.8 |

Signal A never fires. D has weight 0. So Phase 3 was **signal F alone** — a
constant seasonal offset with a non-zero annual mean (+3.21e-6), which fires a
long on every bar of the 7 positive months. It is not a signal, it is a drift
term.

Demeaning F and demoting it to a multiplicative tilt fixes the balance
(98.2% long → 46.7% long) and the strategy collapses to **−7.46%**. Phase 3's
+8.20% was a long-gold bet in a gold bull market, nothing more. **Base switched
to Phase 2**, whose pool is genuinely two-sided (8,251 long / 7,544 short).

### Steps 2-4 — magnitude weights, trade memory, structure, regime buckets

Three causal memory systems, none able to see a trade that had not closed before
the current entry bar:

- **Recency** — win rate / mean R over last 3,5,10,20 closed trades, streak, bars since last win/loss
- **Context (k-NN brain)** — bank over 9 standardised context dims, K=50 nearest past situations, rebuilt every 250 events. "The last 50 times it looked like this, what happened?"
- **Bucket** — conditional mean R by HMM state / session / vol tercile / direction

Plus structure (swing points, break-of-structure, HH/LL counts) and
magnitude-weighted labels (`sample_weight = |R|`).

Correlation of each memory family with the **next** trade's R:

| Feature | corr |
|---|---|
| `knn_meanR` (context) | **+0.0594** |
| `knn_meanR_samedir` | +0.0587 |
| `buck_vol_meanR` | +0.0542 |
| `buck_state_meanR` | +0.0506 |
| `mem_streak` | +0.0118 |
| `mem_meanR_10` | +0.0103 |
| `mem_winrate_10` | −0.0050 |

**Context memory is the strongest; pure recency is worthless.** Knowing *what the
market looked like* beats knowing *whether you've been winning*.

### Results — 60/30/10 sequential, expanding memory

Each segment starts at $5,000. Control = same strong-signal pool, same engine,
no brain filter. Trades are coupled two ways: memory features (decision) and a
realised-performance risk multiplier (size).

| Segment | Brain | Control | Brain DD | Control DD | Trades |
|---|---|---|---|---|---|
| TRAIN (60%, in-sample) | +16.96% | +7.24% | −2.25% | −3.65% | 162 |
| **TEST (30%, OOS)** | **+10.99%** | **+9.55%** | −2.53% | −3.39% | 65 |
| VAL (10%, held out) | −0.18% | −0.18% | −2.73% | −2.73% | 25 |

Continuous compounded run: brain $6,479 vs control $5,864.

Memory features carry **33.9%** of total model gain, structure **10.4%** — the
model leans on memory heavily.

### But the brain's edge does not survive a model swap

Re-running the identical pipeline with random forest instead of XGBoost:

| Segment | XGB brain | RF brain | Control |
|---|---|---|---|
| TEST | +10.99% | **+9.60%** | +9.55% |

RF adds **+0.05pp** where XGB added +1.44pp. The improvement is model-selection
noise on 65 trades, not a reproducible edge. And on VAL the calibrated cut (0.42)
approved **51 of 51** candidates — the brain was inactive, which is why brain and
control are identical there.

**Honest verdict:** the out-of-sample TEST segment is genuinely profitable at
+9.55% (control) to +10.99% (brain), above the 8% target with DD under 3.4% — but
that profit comes from the **Phase 2 classical signal**, not from the brain. The
memory layer is used heavily by the model and does not hurt, but it does not add
reliable PnL. The 10% validation window is too small (25 trades, 2 months) to
conclude anything either way.

## Phase 4b — online brain, concurrent entries, frequency sweep

`phase4b_online_brain.py`. Three requested changes.

### 1. The brain updates after every trade

In Phase 4 memory was precomputed, so the brain never learned from what it
actually did. Here it is a live object. The instant a position closes, its PnL,
R, direction, hold time, exit reason and the full situation vector it was opened
in are absorbed, and the very next decision sees them. Three speeds:

| Component | Update frequency |
|---|---|
| memory bank (recency, bucket stats) | every close, O(1) |
| k-NN context tree | every 25 closes |
| online model (SGD logistic `partial_fit`) | **every close** |
| batch model (XGBoost refit) | every 50 closes |

This introduces genuine policy feedback — memory now depends on which trades the
brain chose — which is what live trading does, but it means results are
policy-dependent and not comparable feature-for-feature with Phase 4.

### 2. Multiple concurrent entries

Engine holds up to `max_concurrent` open positions with a cap on total open risk.
Equity is marked to market every bar, so drawdown includes unrealised losses on
all open positions.

### 3. Trade-frequency sweep — the result is monotonic and negative

Two engine bugs had to be fixed first, both of which were silently destroying the
experiment: the brain took everything during warm-up and blew the total-loss halt
in month 1, and the halt was permanent so months 2-22 were untradeable. Fixes: a
paper-traded warm-up block (full learning, no capital), and each calendar month
treated as an independent $5,000 attempt (the brain's memory is NOT reset).

18 live months, May 2025 - Oct 2026:

| Config | trades/mo | hit % | avg R | mean month | best | worst | months ≥8% | months breaching −5% DD |
|---|---|---|---|---|---|---|---|---|
| **A baseline** | **9.3** | **54.5** | **+0.149** | **+0.73%** | +5.55% | −1.92% | 0/18 | **0** |
| B 2x | 35.4 | 47.2 | −0.044 | −0.83% | +4.96% | −7.79% | 0/18 | 6 |
| C 4x | 70.5 | 45.6 | −0.051 | −1.75% | +7.30% | −7.61% | 0/18 | 16 |
| D 8x | 82.9 | 43.1 | −0.109 | −3.68% | +9.66% | −8.21% | 1/18 | 17 |
| E max | 68.7 | 42.1 | −0.177 | −4.54% | +11.08% | −8.37% | 1/18 | 18 |

Every quality measure degrades monotonically with frequency: hit rate 54.5% →
43.1%, avg R +0.149 → −0.177, mean month +0.73% → −4.54%.

**The two configs that ever hit +8% in a month also breached the −5% daily
drawdown limit in 17 and 18 of 18 months.** They would have failed the challenge
long before reaching the target. Only config A never breaches — and it never
reaches +8% either.

### The one clear win for the brain

Comparing C_4x against C_nofilter — identical frequency, brain on vs off:

| | mean month | DD breaches |
|---|---|---|
| C_4x, brain on | **−1.75%** | **16/18** |
| C_4x, brain off | −3.27% | 18/18 |

**+1.52pp per month and two fewer blown months, at matched frequency.** This is
the clearest evidence in the whole project that the online memory layer does
something real. But note what it is: damage mitigation on a bad configuration,
not profit generation. The brain makes a losing config lose less; it does not
make it win.

### What this means for the challenge

At the frequency where the edge is genuine (~9 trades/month), the strategy makes
**+0.73% per month** with zero drawdown breaches. That is roughly 9%/year, not
8%/month. Trading more to force an 8% month destroys the edge *and* breaches the
daily limit. The gap between "has an edge" and "passes a 1-month 8% challenge"
is the real obstacle, and more trading does not close it.

## Phase 5 candidates

1. **Fix Phase 3's long bias first** — it is a strategy bug, not an ML problem,
   and it is the single largest finding here. Signal F (month_prior) is almost
   always positive and dominates the sparse weight set.
2. **PPO reinforcement learning** (26 mentions) — one paper gives full
   hyperparameters: MLP actor-critic 128/64 ReLU, lr 1e-4, GAE λ=0.95, c=0.5,
   minibatch 64, buffer 832, 3 parallel actors, γ=1, commission 0.08bp. RL
   optimises the sizing/timing policy rather than a label, which sidesteps the
   weak-AUC problem entirely.
3. **More data.** 22 months of gold is ~130k 5-min bars but only a handful of
   independent regime episodes. The flat feature importance and the fold-4 AUC
   collapse are both consistent with not having enough independent events for a
   supervised learner to find a stable edge.
