# ChainSentinel frontend

React + Vite + TypeScript UI for the transaction risk lookup. Talks to the
FastAPI backend in `../app/` over `/api/*` — no other state, no build-time
data fetching.

## Development

```bash
npm install
npm run dev
```

Vite's dev server proxies `/api/*` to `http://127.0.0.1:7860` (see
`vite.config.ts`), so run the FastAPI backend separately:

```bash
cd ..
uvicorn app.app:app --host 0.0.0.0 --port 7860
```

## Production build

```bash
npm run build
```

Outputs to `dist/`, which `app/app.py` serves as static files at `/` (with an
SPA fallback) when it exists. The Render Docker build
(`../deploy/Dockerfile.render`) builds this automatically as part of the image.

## Structure

```
src/
  api.ts                    typed fetch client for /api/*
  riskBands.ts              risk colour bands + reliability badges
  components/
    RiskCard.tsx            score, threshold, reliability disclosure
    SubgraphView.tsx        force-directed 2-hop neighbourhood graph
    NeighbourTable.tsx      sortable neighbour list
  App.tsx                   page layout + state
```
