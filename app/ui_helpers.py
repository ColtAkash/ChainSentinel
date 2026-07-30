"""Formatting helpers shared by the Gradio investigator UI."""

from __future__ import annotations

from typing import Any

from .visualization import risk_band


RELIABILITY_BADGE = {
    "low": "🔴 **Low reliability**",
    "selection-biased": "🟡 **Selection-biased**",
    "in-sample": "🟡 **In-sample**",
    "unlabelled": "⚪ **Unverifiable**",
}


def reliability_markdown(record: dict[str, Any]) -> str:
    """Disclose how much this specific score can be trusted.

    Without this the demo shows a confident 0.95 from a model that is near-random
    on the test window - contradicting the project's own evaluation.
    """
    rel = record.get("reliability")
    if not rel:
        return ""
    badge = RELIABILITY_BADGE.get(rel["level"], f"**{rel['level']}**")
    return f"> {badge} — {rel['reason']}"


def risk_summary_markdown(record: dict[str, Any], stats: dict[str, Any], threshold: float) -> str:
    """The investigator-facing risk card."""
    risk = record["illicit_probability"]
    band = risk_band(risk)
    classification = "HIGH RISK" if risk >= threshold else "LOW RISK"

    truth = record["ground_truth"]
    truth_line = (
        f"`{truth}`" if truth != "unknown"
        else "`unknown` — not labelled in the dataset"
    )

    lines = [
        f"### Transaction `{record['tx_id']}`",
        "",
        reliability_markdown(record),
        "",
        f"| | |",
        f"|---|---|",
        f"| **Estimated illicit probability** | **{risk:.3f}** ({band}) |",
        f"| Classification | **{classification}** |",
        f"| Decision threshold | {threshold:.3f} (selected on validation, frozen) |",
        f"| Node index | {record['node_id']} |",
        f"| Time step | {record['time_step']} |",
        f"| Evaluation split | {record['split']} |",
        f"| Ground-truth label | {truth_line} |",
        f"| Scoring model | {record.get('model', 'graphsage')} |",
    ]

    if stats:
        lines += [
            "",
            "### Local network context",
            "",
            f"- **{stats['n_one_hop_high_risk']} of {stats['n_one_hop']}** direct neighbours "
            f"score above the threshold.",
        ]
        if stats.get("mean_one_hop_risk") is not None:
            lines.append(f"- Mean risk across direct neighbours: **{stats['mean_one_hop_risk']:.3f}**.")
        lines.append(
            f"- The 2-hop neighbourhood adds **{stats['n_two_hop']}** transactions, "
            f"**{stats['n_two_hop_high_risk']}** above threshold."
        )
        if stats.get("n_known_illicit_neighbours"):
            lines.append(
                f"- **{stats['n_known_illicit_neighbours']}** neighbour(s) carry a "
                f"ground-truth illicit label."
            )

    lines += [
        "",
        "> Scores are estimated illicit probabilities from a model trained only on "
        "historical time steps. They are decision support, not a determination of criminality.",
    ]
    return "\n".join(lines)


def neighbour_table(payload: dict[str, Any], limit: int = 25) -> list[list[Any]]:
    """Rows for the neighbour dataframe, highest risk first."""
    rows = []
    neighbours = sorted(
        (n for n in payload["nodes"] if not n["is_center"]),
        key=lambda n: -n["illicit_probability"],
    )
    for node in neighbours[:limit]:
        rows.append([
            node["tx_id"],
            node["hop"],
            round(node["illicit_probability"], 4),
            node["predicted_class"],
            node["ground_truth"],
            node["time_step"],
        ])
    return rows


NEIGHBOUR_COLUMNS = ["txId", "Hop", "Risk", "Predicted", "Ground truth", "Time step"]


def error_markdown(message: str) -> str:
    return f"### Lookup failed\n\n{message}"
