"""FastAPI backend for the AML investigator demo.

Endpoints:

* ``GET /api/predict/{node_id}``  - risk score for one transaction
* ``GET /api/subgraph/{node_id}`` - its 2-hop neighbourhood
* ``GET /api/random_high_risk``   - a random above-threshold test transaction
* ``GET /api/meta``               - model, threshold and split metadata
* ``GET /api/docs``               - OpenAPI documentation

Path parameters are typed ``int``, so a malformed id yields HTTP 422 from
FastAPI's own validation; an id that is well-formed but absent yields 404.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Query

from .inference import get_store

router = APIRouter(prefix="/api", tags=["aml"])
_rng = np.random.default_rng(12345)


def _resolve_or_404(node_id: int) -> int:
    store = get_store()
    resolved = store.resolve(node_id)
    if resolved is None:
        raise HTTPException(
            status_code=404,
            detail=f"Transaction {node_id} not found. Provide a node index in "
                   f"[0, {store.num_nodes - 1}] or a known Elliptic txId.",
        )
    return resolved


@router.get("/meta", summary="Model, threshold and evaluation metadata")
def meta() -> dict[str, Any]:
    store = get_store()
    return {
        "serving_model": store.serving_model,
        "threshold": store.threshold,
        "threshold_policy": store.manifest["threshold_policy"],
        "available_models": store.models,
        "num_nodes": store.num_nodes,
        "num_edges": store.manifest["num_edges"],
        "temporal_split": store.manifest["split"],
        "inference": "precomputed - no model forward pass at request time",
        "measured_performance": store.performance,
    }


@router.get("/predict/{node_id}", summary="Illicit risk score for one transaction")
def predict(
    node_id: int,
    model: str | None = Query(None, description="Override the serving model."),
) -> dict[str, Any]:
    store = get_store()
    if model is not None and model not in store.models:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown model {model!r}. Available: {store.models}",
        )
    resolved = _resolve_or_404(node_id)
    record = store.node_record(resolved, model)
    record["threshold"] = store.threshold
    record["model"] = model or store.serving_model
    return record


@router.get("/subgraph/{node_id}", summary="Local 2-hop neighbourhood")
def subgraph(
    node_id: int,
    num_hops: int = Query(2, ge=1, le=3),
    max_nodes: int = Query(60, ge=2, le=300),
) -> dict[str, Any]:
    store = get_store()
    resolved = _resolve_or_404(node_id)
    result = store.k_hop(resolved, num_hops=num_hops, max_nodes=max_nodes)
    result["threshold"] = store.threshold
    result["model"] = store.serving_model
    return result


@router.get("/random_high_risk", summary="A random above-threshold test transaction")
def random_high_risk(split: str = Query("test", pattern="^(test|val)$")) -> dict[str, Any]:
    store = get_store()
    node = store.random_high_risk(_rng, split=split)
    record = store.node_record(node)
    record["threshold"] = store.threshold
    record["model"] = store.serving_model
    return record


def create_app() -> FastAPI:
    app = FastAPI(
        title="ChainSentinel - AML risk scoring on the Elliptic Bitcoin graph",
        version="1.0.0",
        description=(
            "Temporal GNN risk scoring for Bitcoin transactions. Models are trained on "
            "time steps 1-34, tuned on 35-42 and evaluated on 43-49. Scores are "
            "precomputed; the API performs lookups only."
        ),
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
        redoc_url=None,
    )
    app.include_router(router)

    @app.get("/health", include_in_schema=False)
    def health() -> dict[str, str]:
        get_store()
        return {"status": "ok"}

    # No route is registered at "/" here: app/app.py serves the built React
    # frontend (frontend/dist) at "/" and adds a catch-all SPA fallback. Both
    # are registered on the app returned by this function, after this call, so
    # they don't need to live in this module.

    return app


app = create_app()
