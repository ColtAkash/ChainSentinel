# Deploying the demo to Hugging Face Spaces

The Space serves **precomputed** predictions. It needs `app/` and
`app/artifacts/` only — no dataset, no training code, no torch.

## What gets deployed

```
Space root/
├── README.md                  <- deploy/README_hf.md (YAML front-matter required)
├── Dockerfile                 <- deploy/Dockerfile.hf
├── requirements-serving.txt   <- deploy/requirements-serving.txt
└── app/
    ├── __init__.py  api.py  app.py  inference.py
    ├── ui_helpers.py  visualization.py
    └── artifacts/
        ├── inference.npz      (~6 MB)
        └── manifest.json
```

Total ≈ 6 MB, comfortably inside the free tier. Cold start is a few seconds
because there is no model to load.

## Steps

```bash
# 1. Create the Space (SDK: Docker) at huggingface.co/new-space, then clone it
git clone https://huggingface.co/spaces/<user>/chainsentinel hf-space
cd hf-space

# 2. Copy the serving files across from this repo
cp ../ChainSentinel/deploy/README_hf.md              README.md
cp ../ChainSentinel/deploy/Dockerfile.hf             Dockerfile
cp ../ChainSentinel/deploy/requirements-serving.txt  .
cp -r ../ChainSentinel/app                           .

# 3. artifacts/inference.npz is ~6 MB - use Git LFS if the Space rejects it
git lfs install && git lfs track "*.npz"

# 4. Push
git add -A && git commit -m "Deploy ChainSentinel demo" && git push
```

Update `short_description` and the source link in `README.md` to match your
username before pushing.

## Verifying the deployment

Once the Space is running, the blueprint's demo test set:

| Check | Expected |
|---|---|
| `/health` | `{"status": "ok"}` |
| `/api/meta` | serving model, threshold, **and measured test-window performance** |
| `/api/predict/0` | valid record with a `reliability` block |
| `/api/predict/999999999999` | HTTP 404 |
| `/api/predict/abc` | HTTP 422 |
| `/api/docs` | OpenAPI page renders |
| Random high-risk button | returns a transaction with a 🔴 low-reliability notice |

`scripts/../tests/test_api.py` covers all of these locally; run it against the
Space by pointing `httpx` at the public URL.

## Regenerating the artefacts

If the model or threshold changes:

```bash
python scripts/12_train_serving_model.py   # retrain the served model
python scripts/10_export_predictions.py    # rewrite app/artifacts/
```

Then copy `app/artifacts/` to the Space and push. The manifest carries the
measured performance numbers the UI displays, so they update automatically and
cannot drift out of sync with the model.
