# ChainSentinel — Results Summary

Temporal GNN AML risk scoring on the Elliptic Bitcoin transaction graph.

All numbers below were produced by the scripts in `scripts/`, on an NVIDIA RTX 4060
Laptop GPU (torch 2.13.0+cu130, PyTorch Geometric 2.8.0). Every figure and metric
file referenced here lives in `results/`.

---

## 1. Dataset

| Property | Value |
|---|---:|
| Transaction nodes | 203,769 |
| Directed payment edges | 234,355 |
| Node features | 165 (93 local + 72 aggregated) |
| Labelled nodes | 46,564 (22.9%) |
| — illicit | 4,545 (9.76% of labelled) |
| — licit | 42,019 |
| Unknown (retained in graph) | 157,205 (77.1%) |
| Time steps | 1–49 |

### Data integrity

The three CSVs were validated before use (`results/metrics/data_validation.json`):

| Check | Result |
|---|---:|
| NaN / infinite feature values | 0 |
| Duplicate `txId` rows | 0 |
| Self-loops | 0 |
| Duplicate directed edges | 0 |
| Edges referencing an unknown `txId` | 0 |
| Constant feature columns | 0 |
| Reciprocal edge pairs | 0 |

**No cleaning corrections were required — the source data was already consistent.**
The imputation and de-duplication paths in `src/data_loader.py` exist and are
tested, but did not trigger.

Two loading traps were handled explicitly:

1. **`elliptic_txs_features.csv` has no header row.** Reading it with pandas'
   default `header=0` silently consumes the first transaction as column names.
   The loader sniffs the first line and only treats it as a header if non-numeric.
2. **The paper's "166 features" counts the time step itself.** The file's 167
   columns are `txId` + `time_step` + 165 modelling features. Neither `txId` nor
   `time_step` enters `x`; a test asserts no column of `x` equals either.

### Cross-temporal edges: 0

**Every edge connects two transactions in the same time step.** The graph is 49
temporally disjoint components, not one connected structure. Consequences:

- A test-period node aggregates *only* from contemporaneous neighbours.
- Training labels **cannot** leak into test predictions along edges.
- Graph structure can only supply *within-snapshot* context, never history.

Confirmed by the period-to-period edge count matrix:

|  | → train | → val | → test |
|---|---:|---:|---:|
| **train →** | 156,843 | 0 | 0 |
| **val →** | 0 | 43,853 | 0 |
| **test →** | 0 | 0 | 33,659 |

---

## 2. Methodology

### Temporal split

| Split | Time steps | Nodes in period | Labelled | Illicit | Illicit % |
|---|---|---:|---:|---:|---:|
| Train | 1–34 | 136,265 | 29,894 | 3,462 | **11.58%** |
| Validation | 35–42 | 37,820 | 9,983 | 914 | **9.16%** |
| Test | 43–49 | 29,684 | 6,687 | 169 | **2.53%** |

Random splitting is not used: it would let a model learn from transactions
occurring *after* those it scores, which is impossible in deployment.

**Illicit prevalence falls 4.6× from train to test.** Time step 43 sits
immediately after a dark-market shutdown recorded in the dataset. The test window
is therefore not a mild extrapolation — it is a regime change.

### Leakage controls

- Masks are mutually exclusive; every labelled node belongs to exactly one split
  (asserted, `tests/test_masks.py`).
- Unknown-labelled nodes stay in the graph for message passing but never enter
  loss or labelled metrics.
- **Feature standardisation is fitted on training nodes only** — fitting on the
  full graph would leak future distribution information. Two tests pin this.
- Thresholds, hyperparameters and calibration are selected on validation and
  frozen before test is read.
- Node-index alignment across `x`, `y`, `time_step`, `tx_id` and masks is asserted.

### Class imbalance

Inverse-frequency class weights computed **on the training split only**, applied
through `CrossEntropyLoss`. Baselines use `class_weight="balanced"`.

### Models

| Model | Configuration |
|---|---|
| Logistic Regression | balanced weights, `max_iter=1000`, standardised features |
| Random Forest | 300 trees, balanced, 4-candidate grid tuned on validation PR-AUC |
| GraphSAGE | `SAGEConv(165,128)` → ReLU → Dropout(0.3) → `SAGEConv(128,2)`, mean aggregation |
| GAT | `GATConv(165,32,heads=4)` → ELU → Dropout(0.3) → `GATConv(128,2,heads=1)` |

GNNs: Adam, lr 0.01, weight decay 5e-4, 200 epochs full-batch, checkpoint selected
on **validation PR-AUC**, 5 seeds (42–46).

---

## 3. Model Results

### Primary — test window (steps 43–49), thresholds frozen from validation

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | P@1000 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0410 | 0.1243 | **0.0617** | 0.0503 | **0.7528** | 0.0410 |
| Random Forest | 0.1200 | 0.0178 | 0.0309 | **0.0530** | 0.7379 | 0.0260 |
| XGBoost | 0.0968 | 0.0178 | 0.0300 | 0.0419 | 0.6440 | 0.0290 |
| GraphSAGE | 0.0326 | 0.0178 | 0.0230 | 0.0469 | 0.7312 | 0.0410 |
| GAT | 0.0316 | 0.0178 | 0.0227 | 0.0359 | 0.6620 | 0.0310 |

Random-baseline PR-AUC on this window is 0.0253 (the illicit prevalence). **Every
model collapses to within ~2× of random on precision-recall.** ROC-AUC stays at
0.66–0.75, so the models retain *some* ranking ability, but nothing survives that
is operationally useful at a fixed threshold.

### How to read these numbers — the evaluation hierarchy

Not every number here carries the same evidential weight. In increasing order of
what each can support:

| Evidence | What it estimates | Status |
|---|---|---|
| **Validation (35–42)** | the historical regime; development signal | **selection-biased** — drove model, threshold and calibration choices. Not a forecast. |
| **Test (43–49)** | future performance, single draw | **genuinely held out**, read once. Cleanest single estimate, but one regime. |
| **Rolling origin (§5c)** | robustness across many regimes and horizons | **best estimate** — many origins, horizon-resolved |

Validation figures appear throughout because they are the only regime in which
the models discriminate at all, and they are useful for understanding *what the
models learned*. They are **not** evidence about future performance, and are
labelled as such wherever they appear.

### Secondary — validation window (steps 35–42)

Reported because it is the only regime in which the models discriminate at all.
**Optimistically biased**: this split was used for model and threshold selection.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | P@1000 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.4929 | 0.6433 | 0.5581 | 0.4225 | 0.9072 | 0.5070 |
| Random Forest | 0.9736 | 0.8479 | 0.9064 | 0.9189 | **0.9757** | 0.7980 |
| **XGBoost** | **0.9812** | **0.8578** | **0.9154** | **0.9203** | 0.9694 | **0.8040** |
| GraphSAGE | 0.8650 | 0.7079 | 0.7786 | 0.8097 | 0.9410 | 0.7150 |
| GAT | 0.6789 | 0.6083 | 0.6417 | 0.6739 | 0.9199 | 0.6070 |

These validation figures are consistent with the published Elliptic literature
(Random Forest illicit F1 ≈ 0.8–0.9, GNNs meaningfully lower), which is the main
evidence that the pipeline itself is sound rather than subtly broken.

### Was the comparison fair? Tuning the GNNs

In the tables above, Random Forest received a validation grid search while the
GNNs used blueprint defaults — so "tabular beats GNN" was partly a tuned-versus-
untuned comparison. `scripts/13_tune_gnn.py` closes that gap: 24 configurations
per architecture (hidden width × learning rate × dropout), scored on validation
PR-AUC only, each winner then confirmed across 5 seeds. XGBoost was added on the
tabular side with a search of comparable size.

| Model | Search budget | Val PR-AUC | Val F1 |
|---|---|---:|---:|
| Random Forest | 4 configs | 0.9189 | 0.9064 |
| **XGBoost** | 4 configs | **0.9203** | — |
| GraphSAGE (default) | none | 0.8097 | 0.7786 |
| **GraphSAGE (tuned)** | 24 configs | **0.8354 ± 0.0060** | **0.7950 ± 0.0053** |
| GAT (default) | none | 0.6739 | 0.6417 |
| GAT (tuned) | 24 configs | 0.6721 ± 0.0271 | 0.6227 ± 0.0274 |

Selected: GraphSAGE `hidden=256, lr=0.01, dropout=0.5`; GAT `hidden=256,
lr=0.005, dropout=0.5`. Both prefer a wider layer and heavier dropout than the
blueprint defaults.

**Tuning does not change the conclusion.** GraphSAGE gains +0.026 PR-AUC and GAT
is flat (−0.002, inside its own ±0.027 seed spread). With comparable search
budgets on both sides, the tabular models still lead by **≈0.085 PR-AUC** — an
order of magnitude larger than the seed noise (±0.006). Tuned GNN test-window
performance remains near-random (GraphSAGE PR-AUC 0.0456 ± 0.0039).

XGBoost edging past Random Forest also matters: it shows the tabular ceiling is a
property of the *features*, not an artefact of one algorithm.

### Seed stability (5 seeds)

| Model | Test F1 | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|
| GraphSAGE | 0.0198 ± 0.0062 | 0.0457 ± 0.0017 | 0.7328 ± 0.0098 |
| GAT | 0.0152 ± 0.0088 | 0.0359 ± 0.0014 | 0.6630 ± 0.0072 |

On validation (3 seeds): GraphSAGE F1 0.7488 ± 0.0098, GAT F1 0.6125 ± 0.0318.

### F1 lift

Against the strongest feature-only baseline on test F1 (Logistic Regression, 0.0617):
GraphSAGE **−62.7%**, GAT **−63.1%**. Reported as a derived statistic only —
negative lift on a window where every model is near-random is not informative on
its own.

---

## 4. Alert-Triage Results

Test window: 6,687 labelled transactions, 169 illicit.

| Model | P@100 | R@100 | P@500 | R@500 | P@1000 | R@1000 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.0300 | 0.0178 | 0.0420 | 0.1243 | 0.0410 | **0.2426** |
| Random Forest | 0.0300 | 0.0178 | 0.0180 | 0.0533 | 0.0260 | 0.1538 |
| GraphSAGE | 0.0300 | 0.0178 | 0.0160 | 0.0473 | 0.0410 | **0.2426** |
| GAT | 0.0300 | 0.0178 | 0.0280 | 0.0828 | 0.0310 | 0.1834 |

Review-capacity operating points (`results/metrics/alert_ranking.json`): at a 0.1%
budget (7 alerts) Random Forest achieves precision 0.43 — 17× the base rate — but
recovers only 1.8% of illicit activity. Reviewing 15% of the population is needed
before any model exceeds 25% recall.

**Operational reading:** on the post-shutdown window this system would surface a
handful of genuine hits at the very top of the ranking and miss the large majority.
That is a negative operational result, and it is the finding.

---

## 5. Temporal Robustness

Per-timestep F1 (`results/figures/f1_by_timestep.png`):

| Step | Labelled | Illicit | Prevalence | LogReg | RF | GraphSAGE | GAT |
|---|---:|---:|---:|---:|---:|---:|---:|
| 43 | 1,370 | 24 | 1.75% | 0.0241 | 0.0000 | 0.0000 | 0.0225 |
| 44 | 1,591 | 24 | 1.51% | 0.0485 | 0.0588 | 0.0541 | 0.0541 |
| 45 | 1,221 | 5 | 0.41% | 0.0179 | 0.0000 | 0.0000 | 0.0000 |
| 46 | 712 | 2 | 0.28% | 0.0870 | 0.3333 | 0.5000 | 0.0000 |
| 47 | 846 | 22 | 2.60% | 0.0339 | 0.0000 | 0.0000 | 0.0000 |
| 48 | 471 | 36 | 7.64% | 0.3273 | 0.0000 | 0.0000 | 0.0000 |
| 49 | 476 | 56 | 11.76% | 0.0513 | 0.0339 | 0.0206 | 0.0323 |

Steps 45–46 contain only 5 and 2 illicit transactions respectively, so their F1
values are dominated by single-transaction noise (step 46's "0.5000" is one true
positive). No stable recovery appears at steps 48–49 despite prevalence returning
to ~12%, which argues the failure is a genuine change in what illicit activity
*looks like*, not merely a shift in how much of it there is.

---

## 5b. Leakage Audit — why validation is so much better than test

A validation-to-test drop of 0.919 → 0.053 PR-AUC is large enough that it must be
*explained*, not asserted. `scripts/11_leakage_audit.py` attempts to falsify the
"honest temporal drift" story. Full output: `results/metrics/leakage_audit.json`.

| Check | Result | Reading |
|---|---:|---|
| txId → label re-read from raw CSV (5,000 probes) | **0 mismatches** | no misalignment |
| Feature rows vs source CSV (first 2,000) | **0 mismatches** | no row permutation |
| Scaled train mean / std | **−0.000000 / 1.000000** | fitted on train |
| Scaled val mean | **+0.1842** | *not* ~0 → future never fitted |
| Train feature rows present in val / test | **0 / 0** | no duplicate transfer |
| Shuffled-label RF → val PR-AUC | **0.1116** (prevalence 0.0916) | control collapses correctly |
| Real-label RF → val PR-AUC | **0.9182** | signal is from labels |

**No leakage detected.** The shuffled-label control is the decisive one: if
validation performance came from an artifact rather than the labels, destroying
the labels would not have destroyed the score.

### The collapse is concept drift, not prevalence arithmetic

Two controls separate the candidate explanations:

| Control | Result |
|---|---:|
| Validation PR-AUC **re-scored at the test base rate** (2.53%) | **0.8797 ± 0.0222** |
| Actual test PR-AUC | **0.0539** |
| **Oracle** RF trained *inside* the test window, held-out half | **0.8388** |
| Domain classifier, train vs test features | **AUC 1.0000** |

- Subsampling validation down to the test illicit rate leaves PR-AUC at 0.88.
  **The base-rate change explains almost none of the collapse.**
- An oracle trained on the test period reaches 0.84 on held-out test data. **The
  test window is entirely learnable — with contemporaneous labels.**
- A domain classifier separates train from test features with AUC 1.000, though
  the mean per-feature shift is modest (0.298 sd; 22 of 165 features beyond 0.5 sd).
  Time step is strongly encoded in the aggregated features, so perfect domain
  separability is expected and is not itself evidence of a problem.

**Conclusion: the features still separate illicit from licit after step 43 — the
decision boundary moved.** This is concept drift in the strict sense (P(y|x)
changed), not covariate shift alone and not a base-rate effect. That also explains
why no architecture in this study rescues the test window: the mapping the models
learned from steps 1–34 is simply the wrong mapping for steps 43–49.

It further implies the practical fix is **not** a better architecture but an
operational one: periodic retraining, drift detection on the score distribution,
and analyst feedback to relabel recent periods.

---

## 5c. Rolling-Origin Evaluation

The headline split is a single draw from a single regime, so it cannot separate
*when* you train from *how far ahead* you predict. `scripts/06b_rolling_origin.py`
re-runs the whole protocol at 13 origins across the series.

**Protocol.** For each origin, the model trains on everything up to `origin−4`,
selects its threshold on the four steps ending at `origin`, and is then scored on
each of the next four steps **separately** as horizon h = 1…4. Two schemes run in
parallel:

| Scheme | Training span | Purpose |
|---|---|---|
| **Expanding** | `1 … origin−4` | realistic — keep all history |
| **Sliding** | last 20 steps | training size held constant |

Two design choices matter for what can be concluded:

1. **Horizons are resolved, never pooled.** Within one origin the training set is
   *identical* across h = 1…4, so the horizon comparison is immune to
   training-size confounding by construction (pinned by `tests/test_rolling.py`).
2. **The sliding scheme holds training width fixed across origins**, separating
   "later origin" from "more data" — a confound the expanding scheme alone
   cannot resolve.

Reported as **PR-AUC lift over the random baseline** rather than raw PR-AUC,
because prevalence varies by time step and raw PR-AUC is not comparable across
windows with different base rates. Degradation is measured as **retention**: the
fold's horizon-h PR-AUC divided by its own in-regime (validation) PR-AUC.

### Result: horizon decay is **not** the story

624 fold/horizon/model records across 13 origins and 2 seeds.

**PR-AUC retention vs in-regime performance, averaged over origins (expanding):**

| Model | h=1 | h=2 | h=3 | h=4 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.771 | 0.809 | 0.620 | **0.817** |
| Random Forest | 0.857 | 0.856 | 0.757 | **0.821** |
| GraphSAGE | 0.795 | 0.748 | 0.657 | **0.724** |

The sliding scheme reproduces this almost exactly (RF: 0.856 / 0.861 / 0.750 / 0.810).

**Rank correlation of horizon against retention:**

| Model | ρ(horizon, retention) |
|---|---:|
| Logistic Regression | **−0.029** |
| Random Forest | **−0.095** |
| GraphSAGE | **−0.117** |

**These are approximately zero.** Retention at four steps ahead is *higher* than
at three, and barely below one step ahead. The dip at h=3 is not decay — it is
which calendar steps happen to fall at h=3 across origins.

**The hypothesis that performance decays systematically with prediction horizon is
not supported by this data.** Over a 1–4 step horizon, on this dataset, how far
ahead you predict is close to irrelevant. What matters is *which period* you land
in. Typical retention is 0.65–0.86 — models keep most of their in-regime skill —
except when they hit a regime break, where retention collapses toward zero.

The 43–49 window is therefore **not** a point on a smooth decay curve. It is a
discrete break. That is a materially different operational conclusion: it argues
for **drift detection** (catch the break when it happens) over a fixed retraining
cadence (which would not have helped, since h=1 is no safer than h=4).

### Covariate drift does not predict degradation — and the sign is backwards

| Model | ρ(drift, retention) | ρ(drift, prevalence) | ρ(prevalence, retention) | partial ρ(drift, retention \| prevalence) |
|---|---:|---:|---:|---:|
| Logistic Regression | +0.245 | +0.023 | +0.695 | **+0.319** |
| Random Forest | +0.401 | +0.023 | +0.630 | **+0.499** |
| GraphSAGE | +0.312 | +0.023 | +0.747 | **+0.445** |

The sign is **positive**: time steps whose features sit *further* from the training
distribution are the ones where models retain *more* skill.

The obvious explanation is a prevalence confound — high-prevalence steps being both
easier and more distant from the training mean. **That explanation is wrong.**
ρ(drift, prevalence) = 0.023, essentially zero, and controlling for prevalence
makes the partial correlation *stronger*, not weaker (e.g. RF 0.401 → 0.499). The
association survives the control.

Two things this does establish, and one it does not:

- **Mean-shift covariate drift is not a usable early-warning signal here.** It
  does not merely fail to predict degradation, it points the wrong way. A drift
  monitor built on feature-mean distance would have raised alarms on the periods
  where the model was doing *fine*.
- **Prevalence is by far the strongest correlate of retention** (ρ = 0.63–0.75) —
  models retain skill on steps with more illicit activity. That is partly a
  metric property (PR-AUC is easier at high prevalence) and partly genuine.
- **The positive drift coefficient is not explained.** A plausible reading is that
  large feature shifts accompany bursts of *recognisable* illicit activity, while
  the damaging change at step 43 was a shift in P(y|x) that left feature means
  largely intact — consistent with §5b, where the domain classifier separated
  train from test at AUC 1.000 while the mean shift was only 0.298 sd. This is a
  hypothesis the current experiment cannot test.

**Operational consequence: drift detection for this system must monitor the
score distribution and the realised illicit rate, not input feature means.**

### Does more history help? No.

Expanding minus sliding PR-AUC at 52 matched origin/horizon folds:

| Model | Δ PR-AUC (expanding − sliding) |
|---|---:|
| Logistic Regression | −0.0455 ± 0.1186 |
| Random Forest | **+0.0034 ± 0.0190** |
| GraphSAGE | −0.0114 ± 0.0498 |

All three are within noise of zero, and two are negative. **A 20-step sliding
window matches full history.** Older data is not contributing — consistent with a
world in which the relationship changes over time, and directly useful
operationally: a bounded training window is cheaper and no worse.

---

## 6. Ablation Findings

Three seeds per cell, evaluated on the validation window where the models
discriminate. Real vs shuffled uses the identical training and selection path.

| Model | Variant | Val PR-AUC | Val F1 |
|---|---|---|---|
| GraphSAGE | real graph | **0.7898 ± 0.0030** | 0.7488 ± 0.0098 |
| GraphSAGE | shuffled graph | 0.6426 ± 0.0705 | 0.6818 ± 0.0257 |
| GraphSAGE | + reverse edges | **0.8335 ± 0.0114** | **0.7841 ± 0.0134** |
| GAT | real graph | 0.6429 ± 0.0435 | 0.6125 ± 0.0318 |
| GAT | shuffled graph | 0.3103 ± 0.0172 | 0.3983 ± 0.0143 |
| GAT | + reverse edges | **0.6693 ± 0.0111** | 0.6197 ± 0.0109 |

### Does graph structure carry signal? Yes.

The shuffle control preserves edge count and degree sequence exactly while
destroying the correspondence between a node's features and its neighbourhood:

| Model | Real | Shuffled | Δ | 2 × SE | Separated |
|---|---:|---:|---:|---:|:--:|
| GraphSAGE | 0.7898 | 0.6426 | **+0.1472** | 0.0815 | **yes** |
| GAT | 0.6429 | 0.3103 | **+0.3326** | 0.0540 | **yes** |

Both gaps exceed twice the standard error of the difference. **Real connectivity
is genuinely informative** — the GNNs are not simply acting as feature-only models
with extra parameters.

### Edge direction matters

Adding reverse edges improves both models (GraphSAGE +0.044, GAT +0.026 PR-AUC).
The published graph is directed, so a node aggregates only from its in-neighbours;
making message passing bidirectional lets a transaction see the transactions it
funds as well as those funding it. **The directed default under-uses the graph.**

### Depth

GraphSAGE validation PR-AUC: 1 layer 0.5687 ± 0.0043 → 2 layers 0.7930 ± 0.0090 →
3 layers 0.7854 ± 0.0059. The 1→2 jump is large; the third layer adds nothing and
trends slightly down, consistent with early oversmoothing on a graph whose
components are single time steps.

---

## 7. Calibration

Temperature fitted on validation, reported on test.

| Model | T | Brier (raw) | ECE (raw) | Brier (scaled) | ECE (scaled) | Mean predicted | Observed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 3.301 | 0.21720 | 0.25903 | 0.15501 | 0.26312 | 0.2843 | 0.0253 |
| Random Forest | 0.580 | 0.03502 | 0.04829 | **0.03086** | **0.03437** | 0.0736 | 0.0253 |
| **GraphSAGE** | 2.003 | 0.04009 | 0.04409 | 0.03880 | 0.04269 | **0.0252** | **0.0253** |
| GAT | 1.527 | 0.07635 | 0.10282 | 0.07725 | 0.12281 | 0.1193 | 0.0253 |

**GraphSAGE is almost exactly calibrated in aggregate** on the test window (mean
predicted risk 0.0252 vs observed 0.0253) despite ranking poorly — a reminder that
calibration and discrimination are separate properties. Logistic Regression is
severely over-confident, predicting 11× the true illicit rate.

Temperature scaling is monotone, so it never reorders alerts: PR-AUC and
Precision@K are unchanged by construction (pinned by a test).

Selected thresholds (validation, max-F1): LogReg 0.9384, RF 0.5433,
GraphSAGE 0.7584, GAT 0.8838. The demo serves GraphSAGE at 0.7584.

---

## 8. Explainability

For each flagged transaction (`results/metrics/explanations.json`) the system
produces the 1-hop and 2-hop neighbourhood with per-neighbour risk and ground
truth, GNNExplainer edge and feature attributions, and a deterministic narrative.

A representative example, the highest-risk true illicit test transaction:

```
Transaction 75078587 has an estimated illicit probability of 1.00
(HIGH RISK at the frozen threshold of 0.76).

Local network context:
- 7 of 45 directly connected transactions are also scored above threshold.
- Mean risk across direct neighbours: 0.15.
- The 2-hop neighbourhood contains 3 further transactions, 0 above threshold.

Model attribution:
- Strongest contributing feature indices: #142 (aggregated), #156 (aggregated),
  #136 (aggregated).
- Elliptic feature columns are anonymised, so these are reported as indices and
  block membership only.
```

Attributions are reported as **column indices plus the paper's local/aggregated
block membership**. No semantic names are invented, because the dataset does not
publish them.

Observed pattern: high-risk transactions frequently sit in neighbourhoods that are
mostly *low* risk (7 of 45 above threshold above). The model is not simply
propagating a neighbourhood average.

---

## 9. Main Conclusion

> **Does graph structure materially improve illicit transaction detection under
> this evaluation setup?**

**Two separate answers, and they point in different directions.**

**1. The graph carries real, measurable signal.** The shuffle ablation separates
cleanly for both architectures (GraphSAGE +0.147, GAT +0.333 PR-AUC, both beyond
2 SE). Adding reverse edges improves both further. Relational structure is
genuinely being exploited.

**2. That signal does not make the GNNs the best model here.** On the validation
window, gradient-boosted trees on node features alone (XGBoost PR-AUC 0.9203,
F1 0.9154; Random Forest 0.9189 / 0.9064) beat the best GNN (tuned GraphSAGE,
0.8354 ± 0.0060) by ≈0.085 PR-AUC. That gap survives giving the GNNs a *larger*
search budget than the tabular models, and it is an order of magnitude above seed
noise. Two independent tree ensembles landing within 0.002 of each other, well
above both GNNs, indicates a ceiling set by the features rather than by any one
algorithm. On the test window every model collapses and the differences between
them are not operationally meaningful.

**The honest summary: graph structure adds information, but the Elliptic node
features — which already include 72 neighbourhood-aggregated columns — capture
most of what is predictable, and a strong tabular model exploits them better.**
The aggregated feature block is itself a hand-engineered summary of the local
graph, so the GNN is partly re-deriving information the baseline is handed
directly.

This is the "strong tabular baseline ≥ GNN" outcome the project was designed to
be able to report, and it matches the published literature on this dataset.

**The dominant effect is not architecture at all — it is concept drift.** Moving
from validation to test costs Random Forest 0.87 PR-AUC. No model choice in this
study comes close to mattering that much.

The audit (§5b) pins down *which* kind of failure this is, which matters for what
you would do about it:

- It is **not** leakage — every alignment, preprocessing and duplicate check is
  clean, and the shuffled-label control collapses as it should.
- It is **not** the base-rate change — validation re-scored at the test prevalence
  still reaches 0.88.
- It is **not** that the test window is intrinsically unlearnable — an oracle
  trained inside it reaches 0.84.

What changed is **P(y|x)**: the same feature patterns stopped implying the same
labels after the dark-market shutdown. The correct response is operational, not
architectural. A model frozen on steps 1–34 cannot be fixed by swapping GraphSAGE
for something deeper.

**The rolling-origin study (§5c) then corrected our expectation about what kind of
operational response is warranted.** We expected to find smooth decay with
prediction horizon, which would have implied a retraining *cadence*. We did not
find it — ρ(horizon, retention) ≈ −0.03 to −0.12, and four-step-ahead retention
exceeds three-step. Across 13 origins, models typically retain 65–86% of in-regime
PR-AUC regardless of horizon, and full history is worth nothing over a 20-step
sliding window (Δ PR-AUC +0.003 ± 0.019 for Random Forest).

So the failure mode is **discrete regime breaks, not gradual staleness**. Retraining
on a schedule would not have saved the 43–49 window, because one step ahead is no
safer than four. What is needed is **drift detection** — monitoring the score
distribution and illicit-rate for a break, and treating a detected break as a
signal to stop trusting the model until fresh labels arrive.

This is the single most useful thing the project learned, and it came from an
experiment whose hypothesis was wrong.

---

## 10. Limitations

**Evaluation window.** The mandated test split (43–49) lies entirely after the
dark-market shutdown. It measures robustness to a regime change, not steady-state
detection. Results here should not be read as general accuracy figures, and the
validation-window numbers are selection-biased and should not be read as clean
held-out results either. A rolling-origin evaluation would separate these.

**Small positive counts.** The test window holds 169 illicit transactions; steps
45 and 46 have 5 and 2. Per-timestep metrics there are extremely noisy.

**Labels are not ground truth.** 77% of transactions are unlabelled. "Licit" means
*not known to be illicit*. Real AML labels are incomplete, delayed and biased
toward what was previously caught — models trained on them inherit that bias.

**Anonymised features.** Feature semantics are unpublished, so attributions cannot
be translated into typologies an investigator could act on directly.

**Static graph, transductive setup.** All nodes are present at training time.
A production system faces genuinely unseen transactions and would need inductive
evaluation.

**Rolling-origin scope.** 13 origins over 49 time steps, horizons capped at 4
steps, 2 seeds. The absence of horizon decay is established over a *short*
horizon on *one* dataset; it does not license a claim that decay is absent at
longer horizons or elsewhere. The unexplained positive drift/retention sign
(§5c) is a genuine loose end, not a resolved finding.

**No cost model.** Precision@K treats all errors alike. Real triage weighs
investigation cost against missed-laundering cost.

**Not a compliance system.** This is a portfolio study on a public research
dataset. Scores are not evidence of criminality and must not be used to make
decisions about real people or accounts.

---

## Reproducing

```bash
python scripts/01_cora_tutorial.py       # environment check
python scripts/02_load_elliptic.py       # clean + validate -> data/processed/
python scripts/03_temporal_split.py      # masks + leakage checks
python scripts/04a_baselines.py          # LogReg + Random Forest
python scripts/04b_gnn_models.py         # GraphSAGE + GAT, 5 seeds
python scripts/05_evaluate.py            # comparison table + figures
python scripts/06_alert_ranking.py       # Precision@K, per-timestep
python scripts/07_ablation.py            # shuffle / reverse / depth
python scripts/08_calibration.py         # thresholds + calibration
python scripts/09_explain.py             # subgraphs + attributions
python scripts/10_export_predictions.py  # serving artefacts
python scripts/11_leakage_audit.py       # adversarial leakage + drift audit
pytest tests/ -q                         # 73 tests
```
