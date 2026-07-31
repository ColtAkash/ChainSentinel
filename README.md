# ChainSentinel — Detecting Illicit Bitcoin Transactions with Graph Neural Networks

**Live demo:** [chainsentinel.onrender.com](https://chainsentinel.onrender.com)
· **API docs:** [chainsentinel.onrender.com/api/docs](https://chainsentinel.onrender.com/api/docs)
*(free-tier instance — spins down after 15 min idle; first request after that takes a few seconds to wake it up)*

Temporal GNN-based AML risk scoring on the Elliptic Bitcoin transaction graph,
evaluated against strong feature-only baselines and investigator-oriented
alert-ranking metrics under a strict train-on-the-past / score-the-future protocol.

**Headline finding:** graph structure carries real, measurable signal — but a
Random Forest on node features alone still wins, and temporal distribution shift
dominates every architectural choice.

![Illicit prevalence and class composition across the 49 time steps](results/figures/class_distribution_by_time.png)

*The whole project in one figure: illicit prevalence (bottom) is volatile through
the training period, then collapses after the dark-market shutdown at step 43 —
which is exactly where the held-out test window begins.*

---

## 1. The problem

AML transaction monitoring asks a hard question in real time: *is this payment
part of laundering?* Production systems generate far more alerts than analysts can
review, so the practical objective is not "high accuracy" — with ~2% illicit
prevalence, predicting *licit* for everything scores 97.5%. The objective is
**ranking**: given capacity to investigate K transactions, how much illicit
activity do we actually recover?

This project treats that as the evaluation target throughout.

## 2. Why graphs?

A transaction is often unremarkable in isolation and suspicious only in context —
who funded it, what it funds, whether it sits in a cluster of known-bad activity.
A classifier that sees one row at a time cannot use that. A GNN can, by
aggregating over each transaction's neighbourhood.

That is a hypothesis, not a given. This project tests it explicitly with a
**graph-shuffle control** (below) rather than assuming it.

## 3. Dataset

The [Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set):
203,769 Bitcoin transactions, 234,355 directed payment edges, 165 anonymised
features per transaction, spanning 49 time steps.

| | Count | Share |
|---|---:|---:|
| Illicit | 4,545 | 2.2% |
| Licit | 42,019 | 20.6% |
| **Unknown** | **157,205** | **77.1%** |

Unknown-labelled nodes are **kept in the graph** — they carry neighbourhood
information — but never contribute to loss or to labelled metrics.

The dataset is **not** committed to this repository. Download it and place the
three CSVs in `dataset/`.

### Two loading traps worth knowing about

1. **`elliptic_txs_features.csv` has no header row.** Pandas' default `header=0`
   silently eats the first transaction and names columns after its float values.
2. **The paper's "166 features" includes the time step.** The 167 columns are
   `txId` + `time_step` + 165 modelling features. Neither id nor time step belongs
   in `x` — a test asserts this.

### The finding that shapes everything: zero cross-temporal edges

Every edge connects two transactions **within the same time step**. The graph is
49 disjoint snapshots, not one connected structure.

- Test nodes aggregate only from contemporaneous neighbours.
- Training labels cannot leak into test predictions along edges.
- Graph structure supplies *within-snapshot* context only — never history.

## 4. Evaluation design

```
 Train              Validation        Test
 steps 1–34         steps 35–42       steps 43–49
 29,894 labelled    9,983 labelled    6,687 labelled
 11.58% illicit     9.16% illicit     2.53% illicit
 └─ fit only        └─ model choice,  └─ read once
                       threshold,
                       calibration
```

Random splitting is prohibited here: it lets a model learn from transactions that
happen *after* the ones it scores, which cannot happen in deployment.

**Time step 43 sits just after a dark-market shutdown.** Illicit prevalence drops
4.6× from train to test. This is a regime change, not a mild extrapolation — and
it is the single largest effect in the study.

Leakage controls, all asserted in `tests/`:

- Masks mutually exclusive; unknown labels never enter a mask.
- **Feature standardisation fitted on training nodes only.**
- Thresholds, hyperparameters and calibration selected on validation, frozen
  before test is read.
- Node-index alignment verified across features, labels, time steps and ids.

## 5. Models

| | Model | Configuration |
|---|---|---|
| E1 | Logistic Regression | balanced weights, standardised features |
| E2 | Random Forest | 300 trees, balanced, 4-config grid on **validation** PR-AUC |
| E3 | XGBoost | `scale_pos_weight` from train only, 4-config grid on validation |
| E4 | GraphSAGE | `SAGEConv(165,128)` → ReLU → Dropout(0.3) → `SAGEConv(128,2)` |
| E5 | GAT | `GATConv(165,32,×4 heads)` → ELU → Dropout(0.3) → `GATConv(128,2)` |

GNNs: Adam (lr 0.01, wd 5e-4), 200 epochs full-batch, checkpoint selected on
validation PR-AUC, **5 seeds**, class-weighted loss on training nodes only.

**Every model is tuned on validation only.** The GNNs additionally get a 24-config
search (§ *Was the comparison fair?*), so the headline comparison is not
tuned-versus-untuned.

## 6. Results

### Test window (steps 43–49) — the primary, mandated evaluation

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | P@1000 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.041 | 0.124 | **0.062** | 0.050 | **0.753** | 0.041 |
| Random Forest | 0.120 | 0.018 | 0.031 | **0.053** | 0.738 | 0.026 |
| XGBoost | 0.097 | 0.018 | 0.030 | 0.042 | 0.644 | 0.029 |
| GraphSAGE | 0.033 | 0.018 | 0.023 | 0.047 | 0.731 | 0.041 |
| GAT | 0.032 | 0.018 | 0.023 | 0.036 | 0.662 | 0.031 |

Random-baseline PR-AUC is 0.025. **Every model collapses to near-random on
precision–recall after the shutdown.** ROC-AUC of 0.66–0.75 shows residual ranking
ability, but nothing operationally useful at a fixed threshold.

### Validation window (steps 35–42) — where models still discriminate

Reported because the test window alone cannot separate the models.
**Optimistically biased** — this split drove model and threshold selection.

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.493 | 0.643 | 0.558 | 0.423 | 0.907 |
| Random Forest | 0.974 | 0.848 | 0.906 | 0.919 | **0.976** |
| **XGBoost** | **0.981** | **0.858** | **0.915** | **0.920** | 0.969 |
| GraphSAGE | 0.865 | 0.708 | 0.779 | 0.810 | 0.941 |
| GAT | 0.679 | 0.608 | 0.642 | 0.674 | 0.920 |

### Was the comparison fair? Tuning the GNNs

Random Forest got a validation grid search while the GNNs used blueprint
defaults — so "tabular beats GNN" was partly tuned-versus-untuned.
[`scripts/13_tune_gnn.py`](scripts/13_tune_gnn.py) runs 24 configurations per
architecture (width × learning rate × dropout) on validation PR-AUC, then
confirms each winner across 5 seeds.

| Model | Budget | Val PR-AUC |
|---|---|---:|
| Random Forest | 4 configs | 0.9189 |
| **XGBoost** | 4 configs | **0.9203** |
| GraphSAGE (default) | none | 0.8097 |
| GraphSAGE (tuned) | 24 configs | **0.8354 ± 0.0060** |
| GAT (default) | none | 0.6739 |
| GAT (tuned) | 24 configs | 0.6721 ± 0.0271 |

**Tuning does not change the conclusion.** GraphSAGE gains +0.026; GAT is flat
(−0.002, inside its ±0.027 seed spread). With comparable budgets on both sides the
tabular models still lead by **≈0.085 PR-AUC**, an order of magnitude above seed
noise. XGBoost edging past Random Forest matters too: the tabular ceiling is a
property of the *features*, not of one algorithm.

**Seed stability** (5 seeds, test): GraphSAGE F1 0.0198 ± 0.0062, GAT 0.0152 ± 0.0088.

![Precision-recall curves on the validation window](results/figures/pr_curves_validation.png)

*Validation window, the only regime where models discriminate. Random Forest
(orange, dashed) dominates; GraphSAGE (green, dotted) follows; GAT and Logistic
Regression trail. On the test window these same curves collapse onto the random
baseline — see `results/figures/pr_curves.png`.*

### Is that gap leakage? No — and it was audited, not assumed

A 0.919 → 0.053 drop is exactly the shape leakage makes, so
[`scripts/11_leakage_audit.py`](scripts/11_leakage_audit.py) tries to falsify the
drift explanation:

| Check | Result |
|---|---:|
| txId → label re-read from raw CSV (5,000 probes) | **0 mismatches** |
| Feature rows vs source CSV | **0 mismatches** |
| Scaled train mean / std | **−0.000000 / 1.000000** |
| Scaled **val** mean (≈0 would mean the future was fitted) | **+0.1842** |
| Train feature rows appearing in val / test | **0 / 0** |
| **Shuffled-label** RF → val PR-AUC | **0.1116** (prevalence 0.0916) |
| Real-label RF → val PR-AUC | **0.9182** |

The shuffled-label control is decisive: destroying the labels destroys the score,
so validation performance comes from the labels, not an artifact.

### And it isn't the base rate either — it's concept drift

| Control | Result |
|---|---:|
| Validation PR-AUC **re-scored at the test base rate** (2.53%) | **0.8797 ± 0.0222** |
| Actual test PR-AUC | **0.0539** |
| **Oracle** trained *inside* the test window (held-out half) | **0.8388** |

Subsampling validation to the test prevalence barely moves it (0.88), so the
base-rate change explains almost none of the collapse. An oracle trained on the
test period reaches 0.84, so the window is entirely learnable *with
contemporaneous labels*.

**The features still separate illicit from licit after step 43 — the decision
boundary moved.** P(y|x) changed. That is why no architecture here rescues the
test window, and why the real fix is operational rather than a deeper model.

## 6b. Rolling-origin evaluation — the hypothesis that failed

One test window is one draw from one regime. [`scripts/06b_rolling_origin.py`](scripts/06b_rolling_origin.py)
re-runs the protocol at **13 origins × 2 schemes × 3 models × 2 seeds = 624
records**, scoring each horizon h = 1…4 **separately** so that within an origin the
training set is identical across horizons — making the horizon comparison
confound-free by construction (pinned by `tests/test_rolling.py`).

We expected smooth decay with prediction horizon. **We did not find it.**

PR-AUC retention vs in-regime, expanding window:

| Model | h=1 | h=2 | h=3 | h=4 | ρ(horizon, retention) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.771 | 0.809 | 0.620 | 0.817 | **−0.029** |
| Random Forest | 0.857 | 0.856 | 0.757 | 0.821 | **−0.095** |
| GraphSAGE | 0.795 | 0.748 | 0.657 | 0.724 | **−0.117** |

![Retention versus prediction horizon shows no systematic decay](results/figures/horizon_decay.png)

Retention four steps ahead **exceeds** three steps and nearly matches one step.
Over a 1–4 step horizon, how far ahead you predict is close to irrelevant; *which
period you land in* is what matters. Typical retention is 0.65–0.86 — until a
regime break, where it collapses toward zero.

**So 43–49 is a discrete break, not a point on a decay curve.** That inverts the
operational recommendation: a retraining *cadence* would not have helped, because
h=1 is no safer than h=4. What is needed is **drift detection**.

### Two further results

**Full history is worth nothing.** Expanding minus sliding (20-step window) PR-AUC
over 52 matched folds: LogReg −0.046 ± 0.119, **RF +0.003 ± 0.019**, GraphSAGE
−0.011 ± 0.050. A bounded training window matches all of history — cheaper, and no
worse.

**Feature-mean drift is the wrong monitoring signal.** ρ(drift, retention) is
*positive* (+0.25 / +0.40 / +0.31). The obvious prevalence-confound explanation is
**wrong**: ρ(drift, prevalence) = 0.023, and controlling for prevalence makes the
partial correlation *stronger* (RF 0.401 → 0.499). A drift monitor built on feature
means would have alarmed on the periods where the model was fine. Monitor the
**score distribution and realised illicit rate** instead.

### Alert triage — the operationally meaningful view

6,687 test transactions, 169 illicit:

| Model | P@100 | P@500 | P@1000 | R@1000 |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.030 | 0.042 | 0.041 | **0.243** |
| Random Forest | 0.030 | 0.018 | 0.026 | 0.154 |
| GraphSAGE | 0.030 | 0.016 | 0.041 | **0.243** |
| GAT | 0.030 | 0.028 | 0.031 | 0.183 |

At a 0.1% review budget (7 alerts) Random Forest reaches precision 0.43 — 17× the
base rate — but recovers 1.8% of illicit activity. **A negative operational
result, reported as such.**

## 7. Ablation — does the graph actually help?

The **shuffle control** randomly relabels nodes in the edge list: edge count and
degree sequence are preserved exactly, but each node's neighbourhood becomes
unrelated to its own features and label. Three seeds, validation window.

| Model | Real graph | Shuffled | Δ PR-AUC | 2 × SE | Separated |
|---|---:|---:|---:|---:|:--:|
| GraphSAGE | 0.7898 | 0.6426 | **+0.147** | 0.082 | **yes** |
| GAT | 0.6429 | 0.3103 | **+0.333** | 0.054 | **yes** |

![Graph ablation: real versus shuffled versus reverse-edge graphs](results/figures/ablation_validation_prauc.png)

**Real connectivity is genuinely informative.** Both gaps exceed twice the
standard error of the difference — the GNNs are not feature-only models wearing a
graph costume.

**Edge direction matters.** Adding reverse edges improves both (GraphSAGE
0.790 → **0.834**, GAT 0.643 → **0.669**). The published graph is directed, so
nodes see only in-neighbours; bidirectional message passing lets a transaction see
what it funds as well as what funds it. The directed default under-uses the graph.

**Depth.** GraphSAGE validation PR-AUC: 1 layer 0.569 → 2 layers 0.793 → 3 layers
0.785. The third layer adds nothing, consistent with early oversmoothing on
single-timestep components.

## 8. Calibration

| Model | T | Brier | ECE | Mean predicted | Observed |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 3.30 | 0.2172 | 0.2590 | 0.284 | 0.025 |
| Random Forest | 0.58 | 0.0350 | 0.0483 | 0.074 | 0.025 |
| **GraphSAGE** | 2.00 | 0.0401 | 0.0441 | **0.0252** | **0.0253** |
| GAT | 1.53 | 0.0764 | 0.1028 | 0.119 | 0.025 |

**GraphSAGE is almost exactly calibrated in aggregate** despite ranking poorly —
calibration and discrimination are separate properties. Logistic Regression
predicts 11× the true illicit rate.

Temperature scaling is monotone and therefore never reorders alerts; PR-AUC and
Precision@K are unchanged by construction (pinned by a test). Outputs are
described as *"estimated illicit probability"*, never as "confidence".

## 9. Explainability

For any flagged transaction the system returns its 1- and 2-hop neighbourhood with
per-neighbour risk and ground truth, GNNExplainer edge/feature attributions, and a
deterministic summary:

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

Feature semantics are **not invented** — Elliptic does not publish them, so
attributions are reported as column indices plus the paper's local/aggregated
block membership.

## 10. Demo

**🔗 Live: [chainsentinel.onrender.com](https://chainsentinel.onrender.com)**
(React UI at `/`, JSON API at `/api/*`, docs at `/api/docs`)

Deployed on Render's free Docker tier — no torch/PyG/scikit-learn in the serving
image, since inference is precomputed lookups only. See
[`deploy/DEPLOY.md`](deploy/DEPLOY.md) to redeploy or adapt for another host, and
[`deploy/verify_space.py`](deploy/verify_space.py) for the automated check that
confirmed every endpoint (predictions, error codes, subgraph schema, the
reliability disclosure below, and latency) against the live instance.

FastAPI backend, React + Vite frontend. **All predictions are precomputed** into
an 8.4 MB artefact covering all eight model variants, so a request is a
dictionary lookup — no forward pass, measured **~1 ms** average response locally
(**~90 ms** over the network to the live Render instance).

![Example 2-hop transaction neighbourhood from the demo](results/figures/demo_subgraph_example.png)

*A real example from the demo. Transaction 15106066 scores 0.98 and two of its
three direct neighbours are also high risk — but its ground-truth label is
**licit**. A false positive, shown rather than hidden. Colour encodes risk band,
marker shape encodes ground truth, so identity never rests on colour alone.*

### The demo serves the model the ablation chose, and admits how it performs

Two deliberate decisions:

**It serves reverse-edge GraphSAGE**, not the directed variant used in the main
comparison. The Step 7 ablation found reverse edges to be the strongest
configuration in the project (validation PR-AUC 0.790 → **0.832 ± 0.010**), so
shipping the directed model would deploy a configuration our own experiments beat.

**Every prediction carries a reliability verdict.** A test-window transaction
scoring 0.97 returns:

> 🔴 **Low reliability** — This transaction is in the held-out test window (steps
> 43–49), which follows a dark-market shutdown. The model scores PR-AUC 0.0421
> there against a random baseline of 0.0253 — close to no better than chance.

A demo that displayed a confident 0.97 from a near-random model without that
disclosure would contradict the project's own evaluation, which is exactly the
failure mode this project is about.

Build and run:

```bash
cd frontend && npm install && npm run build && cd ..
uvicorn app.app:app --host 0.0.0.0 --port 7860
```

or, for frontend development with hot reload, run `npm run dev` in `frontend/`
alongside the backend — Vite proxies `/api/*` to it (see `frontend/vite.config.ts`).

| Route | Purpose |
|---|---|
| `/` | React investigator UI (`frontend/`, built to `frontend/dist/`) |
| `/api/predict/{node_id}` | risk score (404 unknown id, 422 malformed) |
| `/api/subgraph/{node_id}` | 2-hop neighbourhood, capped for readability |
| `/api/random_high_risk` | a random above-threshold test transaction |
| `/api/meta` | model, frozen threshold, split metadata |
| `/api/docs` | OpenAPI documentation |

Accepts either an Elliptic `txId` or a node index. The UI renders only the local
neighbourhood — never the 203K-node graph — with risk on a colour ramp and ground
truth on marker shape, so identity never rests on colour alone.

## 11. Reproducibility

```bash
# 1. Environment (GPU). Requires NVIDIA driver >= 580.
python -m venv .venv && .venv/Scripts/activate      # Linux/macOS: source .venv/bin/activate
pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
# CPU-only: pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

# 2. Place the three Elliptic CSVs in dataset/

# 3. Full pipeline
python scripts/01_cora_tutorial.py       # environment check (~82% Cora accuracy)
python scripts/02_load_elliptic.py       # clean + validate the graph
python scripts/03_temporal_split.py      # masks + leakage checks
python scripts/04a_baselines.py          # LogReg + Random Forest
python scripts/04b_gnn_models.py         # GraphSAGE + GAT, 5 seeds
python scripts/05_evaluate.py            # comparison table + figures
python scripts/06_alert_ranking.py       # Precision@K, per-timestep
python scripts/07_ablation.py            # shuffle / reverse-edge / depth
python scripts/08_calibration.py         # thresholds + calibration
python scripts/09_explain.py             # subgraphs + attributions
python scripts/11_leakage_audit.py       # adversarial leakage + drift audit
python scripts/06b_rolling_origin.py     # rolling-origin study (13 origins)
python scripts/13_tune_gnn.py            # 24-config GNN search (fairness fix)
python scripts/12_train_serving_model.py # reverse-edge GraphSAGE for the demo
python scripts/10_export_predictions.py  # serving artefacts

# 4. Tests and demo
pytest tests/ -q                         # 83 tests
uvicorn app.app:app --port 7860
```

Deploying the demo to Hugging Face Spaces: see [`deploy/DEPLOY.md`](deploy/DEPLOY.md).
The Space image is ~785 MB and starts in ~4 s, because serving needs **no torch,
no PyTorch Geometric and no scikit-learn** — only precomputed scores and numpy.

All hyperparameters, split boundaries and seeds live in [`config.yaml`](config.yaml).
Full numbers: [`results/summary.md`](results/summary.md).

### Layout

```
src/          data_loader · temporal_split · models · train · metrics · evaluate
              baselines · calibration · explain · rolling · plots · config · utils
scripts/      01–12, one per pipeline stage
app/          FastAPI API · precomputed inference store
frontend/     React + Vite UI (api.ts client, RiskCard/SubgraphView/NeighbourTable)
deploy/       Render + Hugging Face Dockerfiles, serving requirements, DEPLOY.md
tests/        data · masks · metrics · api · leakage · rolling  (83 tests)
results/      metrics/ · figures/ · predictions/ · checkpoints/ · summary.md
```

## 12. Limitations

- **The test window measures robustness to a regime change**, not steady-state
  detection. Validation numbers are selection-biased. Neither is a clean
  general-accuracy figure; rolling-origin evaluation would separate them.
- **169 illicit transactions in test**; steps 45–46 have 5 and 2. Per-timestep
  metrics there are dominated by single-transaction noise.
- **Labels are not ground truth.** 77% unlabelled; "licit" means *not known to be
  illicit*. Real AML labels are incomplete, delayed, and biased toward what was
  already caught.
- **Anonymised features** cannot be translated into actionable typologies.
- **Transductive and static** — a production system faces genuinely unseen
  transactions.
- **No cost model**; Precision@K treats all errors as equal.
- **Not a compliance system.** Scores are model estimates on a public research
  dataset, not evidence of criminality, and must not drive decisions about real
  people or accounts.

## 13. References

- Weber et al. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph
  Convolutional Networks for Financial Forensics.* KDD Workshop on Anomaly
  Detection in Finance. [arXiv:1908.02591](https://arxiv.org/abs/1908.02591)
- Hamilton, Ying & Leskovec (2017). *Inductive Representation Learning on Large
  Graphs* (GraphSAGE). [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
- Veličković et al. (2018). *Graph Attention Networks.*
  [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)
- Ying et al. (2019). *GNNExplainer: Generating Explanations for Graph Neural
  Networks.* [arXiv:1903.03894](https://arxiv.org/abs/1903.03894)
- Fey & Lenssen (2019). *Fast Graph Representation Learning with PyTorch Geometric.*
  [arXiv:1903.02428](https://arxiv.org/abs/1903.02428)
- [Elliptic Data Set](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) — Elliptic Co.

## Licence

Code: MIT ([LICENSE](LICENSE)). The Elliptic dataset is published under its own
terms and is not redistributed here.
