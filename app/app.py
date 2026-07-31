"""ChainSentinel - AML investigator demo.

A single process serves both the JSON API and the Gradio UI:

* ``/``         - Gradio investigator interface
* ``/api/...``  - FastAPI JSON endpoints
* ``/api/docs`` - OpenAPI documentation

Run with:  ``uvicorn app.app:app --host 0.0.0.0 --port 7860``
"""

from __future__ import annotations

import gradio as gr
import numpy as np

from .api import create_app
from .inference import get_store
from .ui_helpers import NEIGHBOUR_COLUMNS, error_markdown, neighbour_table, risk_summary_markdown
from .visualization import render_subgraph

_rng = np.random.default_rng(20260730)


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

    with gr.Blocks(title="ChainSentinel — AML risk scoring", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# ChainSentinel — transaction risk lookup")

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
            f"Scores are precomputed estimates (model: `{store.serving_model}`, "
            f"threshold `{store.threshold:.3f}`) — not evidence of criminal activity. "
            f"API: [`/api/docs`](/api/docs)."
        )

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
