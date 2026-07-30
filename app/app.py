"""ChainSentinel - AML investigator demo.

A single process serves both the JSON API and the Gradio UI:

* ``/``         - Gradio investigator interface
* ``/api/...``  - FastAPI JSON endpoints
* ``/api/docs`` - OpenAPI documentation

Run with:  ``uvicorn app.app:app --host 0.0.0.0 --port 7860``
"""

from __future__ import annotations

from typing import Any

import gradio as gr
import numpy as np

from .api import create_app
from .inference import get_store
from .ui_helpers import NEIGHBOUR_COLUMNS, error_markdown, neighbour_table, risk_summary_markdown
from .visualization import render_subgraph

_rng = np.random.default_rng(20260730)

INTRO = """
# ChainSentinel — illicit Bitcoin transaction risk scoring

Graph neural network risk scoring on the **Elliptic** Bitcoin transaction graph
(203,769 transactions · 234,355 directed payment edges).

**Strict temporal evaluation — train on the past, score the future:**

| Split | Time steps | Purpose |
|---|---|---|
| Train | 1–34 | model fitting only |
| Validation | 35–42 | model selection, threshold, calibration |
| Test | 43–49 | held out, scored once |

Random train/test splits are **not** used: they let a model learn from
transactions that occur *after* the ones it is scoring, which cannot happen in
deployment.
"""

PERFORMANCE_NOTICE = """
### ⚠️ How well does this model actually work?

| Window | PR-AUC | F1 | What it means |
|---|---:|---:|---|
| Validation (35–42) | **{val_pr:.3f}** | {val_f1:.3f} | strong — but this window chose the model and threshold, so it is optimistic |
| **Test (43–49)** | **{test_pr:.3f}** | {test_f1:.3f} | **near-random** (chance = {base:.3f}) |

**Time step 43 follows a dark-market shutdown.** The relationship between features
and labels changed, and the model — trained on steps 1–34 — collapses there. Scores
shown for test-period transactions are *not reliable*, and the app says so on every
prediction rather than hiding it behind a confident-looking number.

This is a research demonstration of an honest temporal evaluation, **not** a
working AML product.
"""

DISCLAIMER = """
---
**Scope.** Risk scores are model estimates on a public research dataset, produced
for a portfolio project. They are not evidence of criminal activity and must not be
used to make decisions about real people or accounts. Dataset labels are themselves
incomplete: most transactions are unlabelled, and "licit" means *not known to be
illicit*.
"""


def investigate(identifier: str, num_hops: int, max_nodes: int):
    """Look up a transaction and return (risk card, figure, neighbour rows)."""
    store = get_store()
    text = (identifier or "").strip()
    if not text:
        return error_markdown("Enter a transaction id (Elliptic txId or node index)."), None, []

    try:
        value = int(text)
    except ValueError:
        return (
            error_markdown(f"`{text}` is not a valid integer transaction id."),
            None, [],
        )

    node = store.resolve(value)
    if node is None:
        return (
            error_markdown(
                f"Transaction `{value}` is not in the dataset. Provide an Elliptic "
                f"txId, or a node index between 0 and {store.num_nodes - 1}."
            ),
            None, [],
        )

    record = store.node_record(node)
    record["model"] = store.serving_model
    payload = store.k_hop(node, num_hops=int(num_hops), max_nodes=int(max_nodes))

    figure = render_subgraph(payload, store.threshold)
    summary = risk_summary_markdown(record, payload["statistics"], store.threshold)
    return summary, figure, neighbour_table(payload)


def pick_random_high_risk(num_hops: int, max_nodes: int):
    store = get_store()
    node = store.random_high_risk(_rng, split="test")
    return (str(int(store.tx_id[node])), *investigate(str(int(store.tx_id[node])), num_hops, max_nodes))


def build_ui() -> gr.Blocks:
    store = get_store()

    perf = store.performance
    val, test = perf.get("validation_35_42", {}), perf.get("test_43_49", {})

    with gr.Blocks(title="ChainSentinel — AML risk scoring", theme=gr.themes.Soft()) as demo:
        gr.Markdown(INTRO)
        gr.Markdown(PERFORMANCE_NOTICE.format(
            val_pr=val.get("pr_auc", float("nan")), val_f1=val.get("f1", float("nan")),
            test_pr=test.get("pr_auc", float("nan")), test_f1=test.get("f1", float("nan")),
            base=test.get("random_baseline_pr_auc", 0.0253),
        ))

        with gr.Row():
            with gr.Column(scale=3):
                identifier = gr.Textbox(
                    label="Transaction ID",
                    placeholder="Elliptic txId (e.g. 230425980) or node index (0–203768)",
                )
            with gr.Column(scale=1, min_width=180):
                analyze_btn = gr.Button("Analyze", variant="primary")
                random_btn = gr.Button("Random high-risk transaction")

        with gr.Accordion("Display options", open=False):
            with gr.Row():
                num_hops = gr.Slider(1, 3, value=2, step=1, label="Neighbourhood hops")
                max_nodes = gr.Slider(10, 150, value=60, step=10,
                                      label="Max transactions rendered")

        with gr.Row():
            with gr.Column(scale=1):
                summary_out = gr.Markdown()
            with gr.Column(scale=1):
                graph_out = gr.Plot(label="Local transaction neighbourhood")

        neighbours_out = gr.Dataframe(
            headers=NEIGHBOUR_COLUMNS, label="Neighbouring transactions (highest risk first)",
            interactive=False, wrap=True,
        )

        gr.Markdown(
            f"**Scoring model:** `{store.serving_model}` · "
            f"**frozen threshold:** `{store.threshold:.3f}` (chosen on validation) · "
            f"scores are precomputed, so lookups do not run a model forward pass. "
            f"JSON API at [`/api/docs`](/api/docs)."
        )
        gr.Markdown(DISCLAIMER)

        analyze_btn.click(
            investigate, inputs=[identifier, num_hops, max_nodes],
            outputs=[summary_out, graph_out, neighbours_out],
        )
        identifier.submit(
            investigate, inputs=[identifier, num_hops, max_nodes],
            outputs=[summary_out, graph_out, neighbours_out],
        )
        random_btn.click(
            pick_random_high_risk, inputs=[num_hops, max_nodes],
            outputs=[identifier, summary_out, graph_out, neighbours_out],
        )

    return demo


app = create_app()
demo = build_ui()
app = gr.mount_gradio_app(app, demo, path="/")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=7860)
