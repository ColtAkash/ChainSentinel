# Deploying the demo

The demo serves **precomputed** predictions. It needs `app/` and
`app/artifacts/` only — no dataset, no training code, no torch/PyG/scikit-learn.
Verified locally: image builds, runs, and passes the full endpoint check in
under 5 seconds cold start.

## Option A — Render.com (recommended, free, no card required)

Hugging Face Spaces' Docker SDK requires a paid plan, so the free path is a
Docker-native host. Render's free web-service tier fits this project exactly:
the serving image has no ML framework in it, so it's well inside the 512 MB
free-tier RAM limit.

**One-time setup:**

1. Push this repo to GitHub (Render deploys from a connected repo).
2. On [dashboard.render.com](https://dashboard.render.com), **New → Blueprint**,
   connect the GitHub repo. Render reads [`render.yaml`](../render.yaml) at the
   repo root automatically — no manual configuration needed.
3. Click **Apply**. First build takes a few minutes (Node stage builds the
   React frontend, Python stage installs numpy + FastAPI — no torch).

**What Render builds:** [`deploy/Dockerfile.render`](Dockerfile.render), which
copies only `app/` (including the ~8 MB `app/artifacts/inference.npz`) and
[`deploy/requirements-serving.txt`](requirements-serving.txt). It binds
`$PORT`, which Render injects at container start — confirmed locally by running
the image with `PORT=10000` and checking uvicorn actually listens there.

**Free-tier behaviour to expect:**
- The service spins down after 15 minutes idle. The next request cold-starts the
  *container* (not a rebuild) — a few seconds, since there's no model to load.
- 512 MB RAM, which the serving image (no torch/PyG/sklearn) comfortably fits.

**Verify once live:**

```bash
python deploy/verify_space.py https://chainsentinel.onrender.com
```

Runs the full demo test set (predict, subgraph, 404/422, reliability
disclosure, latency) against the deployed URL and exits non-zero on any
failure.

## Option B — Hugging Face Spaces (needs a paid plan for Docker)

If you have a HF Pro/paid plan (or the free tier reintroduces Docker support),
the same serving payload works there. `deploy/Dockerfile.hf` builds the React
frontend the same way as the Render image:

```
Space root/
├── README.md                  <- deploy/README_hf.md (YAML front-matter required)
├── Dockerfile                 <- deploy/Dockerfile.hf
├── requirements-serving.txt   <- deploy/requirements-serving.txt
├── app/
│   ├── __init__.py  api.py  app.py  inference.py
│   └── artifacts/
│       ├── inference.npz      (~8 MB)
│       └── manifest.json
└── frontend/                  <- source only; Dockerfile builds it inside the image
    ├── package.json  package-lock.json
    └── src/
```

```bash
git clone https://huggingface.co/spaces/<user>/chainsentinel hf-space
cd hf-space
cp ../ChainSentinel/deploy/README_hf.md              README.md
cp ../ChainSentinel/deploy/Dockerfile.hf             Dockerfile
cp ../ChainSentinel/deploy/requirements-serving.txt  .
cp -r ../ChainSentinel/app                           .
cp -r ../ChainSentinel/frontend                      .
rm -rf frontend/node_modules frontend/dist           # source only; image builds it
git lfs install && git lfs track "*.npz"     # inference.npz needs LFS
git add -A && git commit -m "Deploy ChainSentinel demo" && git push
```

Update `short_description` and the source link in `README.md` to your username
first. [`deploy/push_to_hf.sh`](push_to_hf.sh) automates these steps.

## Checklist (either host)

| Check | Expected |
|---|---|
| `/health` | `{"status": "ok"}` |
| `/api/meta` | serving model, threshold, **and measured test-window performance** |
| `/api/predict/0` | valid record with a `reliability` block |
| `/api/predict/999999999999` | HTTP 404 |
| `/api/predict/abc` | HTTP 422 |
| `/api/docs` | OpenAPI page renders |
| Random high-risk button | returns a transaction with a 🔴 low-reliability notice |

`deploy/verify_space.py <url>` runs all of these against a live deployment.

## Regenerating the artefacts

If the model or threshold changes:

```bash
python scripts/12_train_serving_model.py   # retrain the served model
python scripts/10_export_predictions.py    # rewrite app/artifacts/
```

Push again (Render redeploys automatically via `autoDeploy: true` in
`render.yaml`; on HF, copy `app/artifacts/` and push). The manifest carries the
measured performance numbers the UI displays, so they update automatically and
cannot drift out of sync with the model.
