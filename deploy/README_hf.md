---
title: ChainSentinel - Illicit Bitcoin Transaction Risk Scoring
emoji: 🔗
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Temporal GNN AML risk scoring on the Elliptic Bitcoin graph
---

# ChainSentinel

Graph neural network risk scoring for Bitcoin transactions, on the
[Elliptic dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
(203,769 transactions, 234,355 payment edges).

## Strict temporal evaluation

| Split | Time steps | Purpose |
|---|---|---|
| Train | 1–34 | model fitting only |
| Validation | 35–42 | model selection, threshold, calibration |
| Test | 43–49 | held out, scored once |

Random train/test splits are **not** used. They let a model learn from
transactions occurring *after* the ones it scores, which cannot happen in
deployment.

## How well does this model actually work?

| Window | PR-AUC | F1 |
|---|---:|---:|
| Validation (35–42) | 0.832 | 0.786 |
| **Test (43–49)** | **0.042** | **0.017** |

Random-baseline PR-AUC on the test window is **0.025**.

**Time step 43 follows a dark-market shutdown.** The relationship between features
and labels changed, and a model trained on steps 1–34 collapses to near-random
there. Every prediction in this app carries a reliability verdict saying so.

This is a demonstration of honest temporal evaluation, **not** a working AML
product. Scores are model estimates on a public research dataset — not evidence of
criminal activity, and not usable for decisions about real people or accounts.

## What the demo does

- Enter an Elliptic `txId` or a node index, or press **Random high-risk transaction**
- See the estimated illicit probability against a threshold frozen on validation
- Inspect the local 2-hop neighbourhood (never the full 203K-node graph)
- Read neighbour statistics and ground-truth labels where known

JSON API at [`/api/docs`](/api/docs) — `/api/predict/{id}`, `/api/subgraph/{id}`,
`/api/meta`.

Inference is **precomputed**: requests are dictionary lookups, ~1 ms, with no
model forward pass.

## Source

Full pipeline, ablations, leakage audit and rolling-origin study:
[github.com/akashkannan/ChainSentinel](https://github.com/akashkannan/ChainSentinel)
