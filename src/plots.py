"""Figure generation.

Colour decisions follow a validated categorical palette: one fixed hue per model
(colour follows the entity, never its rank), a single-hue blue ramp for magnitude
heatmaps, and recessive chrome. Every multi-series figure carries a legend, and
line style is used as a secondary encoding so identity never rests on colour alone.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# --- palette ---------------------------------------------------------------------
SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"

# Fixed slot per model - validated all-pairs for CVD and normal vision.
# Hue encodes model FAMILY, line style separates members within a family.
#
# Five distinct hues cannot clear the all-pairs colour-blindness and
# normal-vision floors on this surface (red vs orange measures ΔE 7.1 normal
# vision, well under the 15 floor), so adding XGBoost as a fifth hue would make
# it visually indistinguishable from Random Forest - the exact pair a reader most
# needs to compare. Four hues validate cleanly, so the two tree ensembles share
# the orange family and are told apart by dash pattern plus the legend.
MODEL_COLORS: dict[str, str] = {
    "logistic_regression": "#2a78d6",        # blue   - linear
    "random_forest": "#eb6834",              # orange - tree ensemble
    "xgboost": "#eb6834",                    # orange - tree ensemble
    "graphsage": "#1baf7a",                  # aqua   - GraphSAGE family
    "graphsage_reverse_edges": "#1baf7a",
    "graphsage_tuned": "#1baf7a",
    "gat": "#4a3aa7",                        # violet - GAT family
    "gat_tuned": "#4a3aa7",
}
MODEL_LINESTYLES: dict[str, Any] = {
    "logistic_regression": "-",
    "random_forest": (0, (5, 2)),
    "xgboost": (0, (1, 1)),
    "graphsage": (0, (1, 1.5)),
    "graphsage_reverse_edges": "-",
    "graphsage_tuned": "-",
    "gat": (0, (4, 1.5, 1, 1.5)),
    "gat_tuned": "-",
}
EXTRA_COLORS = ["#e87ba4", "#eda100", "#008300", "#898781"]

# Bars cannot carry a dash pattern, so same-hue models are separated by hatch.
MODEL_HATCH: dict[str, str] = {"xgboost": "///", "graphsage_tuned": "///", "gat_tuned": "///"}


def model_hatch(name: str) -> str | None:
    return MODEL_HATCH.get(name)

MODEL_LABELS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "graphsage": "GraphSAGE",
    "gat": "GAT",
    "graphsage_reverse_edges": "GraphSAGE (+rev)",
    "graphsage_tuned": "GraphSAGE (tuned)",
    "gat_tuned": "GAT (tuned)",
}

BLUE_RAMP = LinearSegmentedColormap.from_list(
    "chain_blue", ["#eaf2fd", "#cde2fb", "#9ec5f4", "#5598e7", "#2a78d6", "#184f95", "#0d366b"]
)

ILLICIT_COLOR = "#d03b3b"   # status: critical
LICIT_COLOR = "#2a78d6"
UNKNOWN_COLOR = "#898781"


def model_color(name: str, fallback_index: int = 0) -> str:
    return MODEL_COLORS.get(name, EXTRA_COLORS[fallback_index % len(EXTRA_COLORS)])


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name.replace("_", " ").title())


def apply_style() -> None:
    """Recessive chrome: hairline grid behind the data, muted axes, no top/right spines."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "600",
        "axes.titlecolor": INK_PRIMARY,
        "axes.labelcolor": INK_SECONDARY,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRIDLINE,
        "grid.linewidth": 0.7,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_SECONDARY,
        "ytick.labelcolor": INK_SECONDARY,
        "legend.frameon": False,
        "legend.labelcolor": INK_SECONDARY,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def _finish(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ax in fig.axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.savefig(path)
    plt.close(fig)
    return path


# --- Step 3: split diagnostics ----------------------------------------------------

def plot_class_distribution_by_time(per_step: dict, split_bounds: dict, path: str | Path) -> Path:
    """Stacked illicit/licit/unknown counts per time step, with split bands marked."""
    apply_style()
    key = str_or_int(per_step)
    steps = sorted(int(t) for t in per_step)
    illicit = np.array([per_step[key(t)]["n_illicit"] for t in steps])
    licit = np.array([per_step[key(t)]["n_licit"] for t in steps])
    unknown = np.array([per_step[key(t)]["n_unknown"] for t in steps])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)

    ax1.bar(steps, unknown, color=UNKNOWN_COLOR, label="Unknown", width=0.8)
    ax1.bar(steps, licit, bottom=unknown, color=LICIT_COLOR, label="Licit", width=0.8)
    ax1.bar(steps, illicit, bottom=unknown + licit, color=ILLICIT_COLOR, label="Illicit", width=0.8)
    ax1.set_ylabel("Transactions")
    ax1.set_title("Class composition by time step")
    ax1.legend(loc="upper right", ncol=3)

    total_labelled = np.maximum(illicit + licit, 1)
    ax2.bar(steps, 100 * illicit / total_labelled, color=ILLICIT_COLOR, width=0.8)
    ax2.set_ylabel("Illicit % of labelled")
    ax2.set_xlabel("Time step")
    ax2.set_title("Illicit prevalence among labelled transactions")

    _mark_splits(ax1, split_bounds)
    _mark_splits(ax2, split_bounds, annotate=True)
    fig.tight_layout()
    return _finish(fig, path)


def str_or_int(mapping: dict):
    """Per-step dicts survive a JSON round trip with string keys; normalise lookups."""
    sample = next(iter(mapping))
    return (lambda t: str(t)) if isinstance(sample, str) else (lambda t: int(t))


def _mark_splits(ax: plt.Axes, split_bounds: dict, annotate: bool = False) -> None:
    """Shade each period and draw a hard rule at every boundary.

    The washes alone are too close in value to separate reliably, so the dashed
    boundary lines carry the distinction and the labels name each period.
    """
    washes = {"train": 0.0, "val": 0.30, "test": 0.0}
    for name, (lo, hi) in split_bounds.items():
        if washes.get(name):
            ax.axvspan(lo - 0.5, hi + 0.5, color=GRIDLINE, alpha=washes[name], zorder=0)
        ax.axvline(lo - 0.5, color=AXIS, linewidth=1.1, linestyle=(0, (4, 3)), zorder=1)
        if annotate:
            ax.annotate(
                name.upper(), xy=((lo + hi) / 2, 0.97), xycoords=("data", "axes fraction"),
                ha="center", va="top", fontsize=9, color=INK_MUTED, weight="600",
            )


def plot_node_count_by_time(per_step: dict, split_bounds: dict, path: str | Path) -> Path:
    apply_style()
    key = str_or_int(per_step)
    steps = sorted(int(t) for t in per_step)
    counts = [per_step[key(t)]["n_nodes"] for t in steps]

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(steps, counts, color=LICIT_COLOR, width=0.8)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Transactions")
    ax.set_title("Graph size by time step")
    _mark_splits(ax, split_bounds, annotate=True)
    fig.tight_layout()
    return _finish(fig, path)


# --- Step 5: model comparison -----------------------------------------------------

def plot_training_curves(histories: dict[str, dict], path: str | Path) -> Path:
    """Train loss, validation F1 and validation PR-AUC for each GNN."""
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    panels = [
        ("train_loss", "Training loss", "Loss"),
        ("val_f1", "Validation F1 (threshold 0.5)", "F1"),
        ("val_pr_auc", "Validation PR-AUC", "PR-AUC"),
    ]
    for ax, (key, title, ylabel) in zip(axes, panels):
        for name, hist in histories.items():
            ax.plot(
                hist["epoch"], hist[key],
                color=model_color(name), linestyle=MODEL_LINESTYLES.get(name, "-"),
                linewidth=2, label=model_label(name),
            )
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
    axes[0].legend(loc="upper right")
    fig.tight_layout()
    return _finish(fig, path)


def plot_pr_curves(
    curves: dict[str, dict],
    prevalence: float,
    path: str | Path,
    window_label: str = "test period (steps 43-49)",
) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, (name, curve) in enumerate(curves.items()):
        ax.plot(
            curve["pr"]["recall"], curve["pr"]["precision"],
            color=model_color(name, i), linestyle=MODEL_LINESTYLES.get(name, "-"),
            linewidth=2, label=model_label(name),
        )
    ax.axhline(prevalence, color=INK_MUTED, linewidth=1, linestyle=":",
               label=f"Random baseline ({prevalence:.3f})")
    ax.set_xlabel("Recall (illicit)")
    ax.set_ylabel("Precision (illicit)")
    ax.set_title(f"Precision-Recall - {window_label}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _finish(fig, path)


def plot_roc_curves(curves: dict[str, dict], path: str | Path) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for i, (name, curve) in enumerate(curves.items()):
        ax.plot(
            curve["roc"]["fpr"], curve["roc"]["tpr"],
            color=model_color(name, i), linestyle=MODEL_LINESTYLES.get(name, "-"),
            linewidth=2, label=model_label(name),
        )
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linewidth=1, linestyle=":", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - test period (secondary diagnostic)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _finish(fig, path)


def plot_confusion_matrix(cm: dict[str, int], model_name: str, path: str | Path) -> Path:
    """Single-hue magnitude ramp; counts are printed so the figure is readable alone."""
    apply_style()
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
    fig, ax = plt.subplots(figsize=(5, 4.4))

    # Normalise per true-class row so colour reflects rate, not class size.
    row_totals = matrix.sum(axis=1, keepdims=True).clip(min=1)
    ax.imshow(matrix / row_totals, cmap=BLUE_RAMP, vmin=0, vmax=1)

    labels = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            rate = matrix[i, j] / row_totals[i, 0]
            ax.text(
                j, i, f"{labels[i][j]}\n{int(matrix[i, j]):,}\n{rate:.1%}",
                ha="center", va="center", fontsize=11, weight="600",
                color="#ffffff" if rate > 0.55 else INK_PRIMARY,
            )
    ax.set_xticks([0, 1], ["Predicted licit", "Predicted illicit"])
    ax.set_yticks([0, 1], ["True licit", "True illicit"])
    ax.set_title(f"Confusion matrix - {model_label(model_name)}")
    ax.grid(False)
    fig.tight_layout()
    return _finish(fig, path)


def plot_model_comparison(summary: dict[str, dict], metrics: Sequence[str], path: str | Path) -> Path:
    """One panel per metric - never two scales on one axis."""
    apply_style()
    names = list(summary)
    titles = {
        "f1": "F1 (illicit)", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
        "precision": "Precision (illicit)", "recall": "Recall (illicit)",
        "precision_at_1000": "Precision@1000",
    }
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.2 * len(metrics), 4.2))
    axes = np.atleast_1d(axes)

    for ax, metric in zip(axes, metrics):
        values, errors = [], []
        for name in names:
            values.append(summary[name].get(metric, float("nan")))
            errors.append(summary[name].get(f"{metric}_std", 0.0) or 0.0)
        colors = [model_color(n, i) for i, n in enumerate(names)]
        bars = ax.bar(
            range(len(names)), values, color=colors, width=0.62,
            hatch=[model_hatch(n) for n in names],
            edgecolor=SURFACE, linewidth=0.8,
            yerr=errors if any(errors) else None,
            error_kw={"ecolor": INK_MUTED, "elinewidth": 1.2, "capsize": 4},
        )
        # Direct value labels - the relief for low-contrast fills.
        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.3f}", xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 4), textcoords="offset points",
                ha="center", fontsize=9, color=INK_SECONDARY, weight="600",
            )
        ax.set_xticks(range(len(names)), [model_label(n) for n in names], rotation=20, ha="right")
        ax.set_title(titles.get(metric, metric))
        ax.set_ylim(0, max([v for v in values if not np.isnan(v)] + [0.1]) * 1.22)
    fig.tight_layout()
    return _finish(fig, path)


# --- Step 6: alert ranking & temporal robustness ----------------------------------

def plot_k_metric(
    per_model: dict[str, dict[str, float]], metric_name: str, title: str, path: str | Path
) -> Path:
    """Grouped bars of Precision@K or Recall@K across models."""
    apply_style()
    names = list(per_model)
    ks = list(next(iter(per_model.values())))
    width = 0.8 / max(len(names), 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    for i, name in enumerate(names):
        offsets = np.arange(len(ks)) + i * width - 0.4 + width / 2
        values = [per_model[name][k] for k in ks]
        bars = ax.bar(offsets, values, width=width * 0.9,
                      color=model_color(name, i), label=model_label(name),
                      hatch=model_hatch(name), edgecolor=SURFACE, linewidth=0.6)
        for bar, value in zip(bars, values):
            ax.annotate(f"{value:.2f}", xy=(bar.get_x() + bar.get_width() / 2, value),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=INK_SECONDARY)
    ax.set_xticks(range(len(ks)), [f"K={k}" for k in ks])
    ax.set_ylabel(metric_name)
    ax.set_title(title)
    # Legend sits outside the axes: with five series the in-plot placement
    # collided with both the bars and their value labels.
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    ax.set_ylim(0, max(max(v.values()) for v in per_model.values()) * 1.18)
    fig.tight_layout()
    return _finish(fig, path)


def plot_alert_curves(curves: dict[str, dict], n_positive: int, path: str | Path) -> Path:
    """Illicit recall as a function of how many alerts an investigator reviews."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for i, (name, curve) in enumerate(curves.items()):
        ax.plot(curve["k"], curve["recall"], color=model_color(name, i),
                linestyle=MODEL_LINESTYLES.get(name, "-"), linewidth=2, label=model_label(name))
    ax.set_xlabel("Alerts reviewed (ranked by predicted illicit probability)")
    ax.set_ylabel("Illicit recall")
    ax.set_title(f"Alert-capacity curve - {n_positive:,} illicit transactions in test period")
    ax.set_xscale("log")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _finish(fig, path)


def plot_metric_by_timestep(
    per_model: dict[str, dict[int, float]], metric_name: str, path: str | Path
) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, (name, series) in enumerate(per_model.items()):
        steps = sorted(series)
        ax.plot(steps, [series[s] for s in steps], color=model_color(name, i),
                linestyle=MODEL_LINESTYLES.get(name, "-"), linewidth=2,
                marker="o", markersize=6, label=model_label(name))
    ax.set_xlabel("Test time step")
    ax.set_ylabel(metric_name)
    ax.set_title(f"{metric_name} by test time step")
    ax.legend(loc="best", ncol=2)
    fig.tight_layout()
    return _finish(fig, path)


# --- Step 8: calibration ----------------------------------------------------------

def plot_calibration(curves: dict[str, dict], briers: dict[str, float], path: str | Path) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], color=INK_MUTED, linestyle=":", linewidth=1, label="Perfect calibration")
    for i, (name, curve) in enumerate(curves.items()):
        mean_pred = np.array(curve["mean_predicted"], dtype=float)
        observed = np.array(curve["observed_frequency"], dtype=float)
        valid = ~np.isnan(mean_pred)
        ax.plot(mean_pred[valid], observed[valid], color=model_color(name, i),
                linestyle=MODEL_LINESTYLES.get(name, "-"), linewidth=2, marker="o", markersize=7,
                label=f"{model_label(name)} (Brier {briers.get(name, float('nan')):.4f})")
    ax.set_xlabel("Mean predicted illicit probability")
    ax.set_ylabel("Observed illicit frequency")
    ax.set_title("Reliability diagram - test period")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    fig.tight_layout()
    return _finish(fig, path)


# --- Step 6b: rolling-origin evaluation -------------------------------------------

def plot_rolling_origin(rows: list[dict], models: Sequence[str], path: str | Path) -> Path:
    """PR-AUC lift over the random baseline at each origin, one panel per scheme.

    Lift rather than raw PR-AUC, because prevalence varies across time steps and
    raw PR-AUC is not comparable between windows with different base rates.
    """
    apply_style()
    schemes = ["expanding", "sliding"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)

    for ax, scheme in zip(np.atleast_1d(axes), schemes):
        for i, model in enumerate(models):
            by_origin: dict[int, list[float]] = {}
            for row in rows:
                if row["scheme"] != scheme or row["model"] != model:
                    continue
                by_origin.setdefault(row["origin"], []).append(
                    row["eval_pr_auc_lift_over_random"]
                )
            if not by_origin:
                continue
            origins = sorted(by_origin)
            means = [float(np.nanmean(by_origin[o])) for o in origins]
            ax.plot(origins, means, color=model_color(model, i),
                    linestyle=MODEL_LINESTYLES.get(model, "-"), linewidth=2,
                    marker="o", markersize=6, label=model_label(model))

        ax.axhline(1.0, color=INK_MUTED, linewidth=1, linestyle=":")
        ax.annotate("random baseline", xy=(0.02, 1.0), xycoords=("axes fraction", "data"),
                    xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=INK_MUTED)
        ax.set_xlabel("Origin (last time step used for training/validation)")
        ax.set_title(f"{scheme.title()} window")
        ax.set_yscale("log")
    np.atleast_1d(axes)[0].set_ylabel("PR-AUC lift over random (log scale)")
    np.atleast_1d(axes)[0].legend(loc="lower left")
    fig.suptitle("Rolling-origin performance by training origin", color=INK_PRIMARY,
                 fontsize=12, weight="600")
    fig.tight_layout()
    return _finish(fig, path)


def plot_horizon_decay(
    summary: dict[str, dict[int, dict]], models: Sequence[str], path: str | Path
) -> Path:
    """PR-AUC retention vs prediction horizon, averaged across origins."""
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)

    for ax, scheme in zip(np.atleast_1d(axes), ["expanding", "sliding"]):
        for i, model in enumerate(models):
            entry = summary.get(f"{scheme}/{model}")
            if not entry:
                continue
            horizons = sorted(int(h) for h in entry)
            values = [entry[h]["pr_auc_retention_mean"] for h in horizons]
            ax.plot(horizons, values, color=model_color(model, i),
                    linestyle=MODEL_LINESTYLES.get(model, "-"), linewidth=2,
                    marker="o", markersize=7, label=model_label(model))
            for h, v in zip(horizons, values):
                ax.annotate(f"{v:.2f}", xy=(h, v), xytext=(0, 7),
                            textcoords="offset points", ha="center",
                            fontsize=8, color=INK_SECONDARY)
        ax.axhline(1.0, color=INK_MUTED, linewidth=1, linestyle=":")
        ax.set_xlabel("Prediction horizon (time steps ahead)")
        ax.set_xticks([1, 2, 3, 4])
        ax.set_title(f"{scheme.title()} window")
    np.atleast_1d(axes)[0].set_ylabel("PR-AUC retained vs in-regime")
    np.atleast_1d(axes)[0].legend(loc="best")
    # Title states what the data shows, not the hypothesis that motivated the plot.
    fig.suptitle("Retention vs prediction horizon - no systematic decay",
                 color=INK_PRIMARY, fontsize=12, weight="600")
    fig.tight_layout()
    return _finish(fig, path)


def plot_drift_vs_degradation(
    rows: list[dict], models: Sequence[str], path: str | Path
) -> Path:
    """Scatter of covariate-shift magnitude against retained performance."""
    apply_style()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    for i, model in enumerate(models):
        sel = [r for r in rows if r["model"] == model]
        if not sel:
            continue
        drift = np.array([r["drift_mean_abs_standardised_shift"] for r in sel], dtype=float)
        retention = np.array([r["pr_auc_retention"] for r in sel], dtype=float)
        ok = ~(np.isnan(drift) | np.isnan(retention))
        ax.scatter(drift[ok], retention[ok], s=34, alpha=0.75,
                   color=model_color(model, i), edgecolors="#ffffff", linewidths=0.6,
                   label=model_label(model))

    ax.axhline(1.0, color=INK_MUTED, linewidth=1, linestyle=":")
    ax.set_xlabel("Covariate shift vs training window (mean |standardised mean shift|)")
    ax.set_ylabel("PR-AUC retained vs in-regime")
    # The observed association is positive and survives controlling for prevalence
    # (partial rho 0.32-0.50). Feature-mean drift is therefore not a usable
    # degradation signal here; the title states that rather than implying decay.
    ax.set_title("Drift vs retention - feature-mean drift does not predict degradation")
    ax.set_yscale("symlog", linthresh=0.05)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _finish(fig, path)


# --- Step 7: ablations ------------------------------------------------------------

def plot_ablation(rows: list[dict], metric: str, title: str, path: str | Path) -> Path:
    """Grouped comparison of graph variants, with per-seed error bars."""
    apply_style()
    variants = sorted({r["variant"] for r in rows}, key=lambda v: (v != "real_graph", v))
    models = sorted({r["model"] for r in rows})
    width = 0.8 / max(len(models), 1)

    fig, ax = plt.subplots(figsize=(1.9 * len(variants) + 3.5, 4.8))
    for i, model in enumerate(models):
        values, errors = [], []
        for variant in variants:
            match = [r for r in rows if r["model"] == model and r["variant"] == variant]
            values.append(match[0][metric]["mean"] if match else np.nan)
            errors.append(match[0][metric]["std"] if match else 0.0)
        offsets = np.arange(len(variants)) + i * width - 0.4 + width / 2
        bars = ax.bar(offsets, values, width=width * 0.9, color=model_color(model, i),
                      label=model_label(model), yerr=errors,
                      error_kw={"ecolor": INK_MUTED, "elinewidth": 1.2, "capsize": 4})
        for bar, value in zip(bars, values):
            if not np.isnan(value):
                ax.annotate(f"{value:.3f}", xy=(bar.get_x() + bar.get_width() / 2, value),
                            xytext=(0, 8), textcoords="offset points",
                            ha="center", fontsize=8, color=INK_SECONDARY)
    ax.set_xticks(range(len(variants)),
                  [v.replace("_", " ").title() for v in variants], rotation=15, ha="right")
    ax.set_ylabel(metric.replace("_", " ").upper())
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _finish(fig, path)
