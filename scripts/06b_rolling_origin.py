"""Step 6b - rolling-origin temporal evaluation.

Additive: this does not modify the headline 1-34 / 35-42 / 43-49 result. It asks
a different question - does performance decay *systematically* with prediction
horizon and drift, or was 43-49 simply one bad regime?

Two schemes are run so that "later origin" and "more training data" can be told
apart, and horizons are scored separately rather than pooled.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from collections import defaultdict

import numpy as np

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.plots import (
    plot_drift_vs_degradation,
    plot_horizon_decay,
    plot_rolling_origin,
)
from src.rolling import make_origins, run_origin
from src.utils import describe_device, get_device, get_logger, save_json

logger = get_logger("06b_rolling")

MODELS = ("logistic_regression", "random_forest", "graphsage")
SEEDS = (42, 43)
MAX_HORIZON = 4
VAL_STEPS = 4
STRIDE = 2
FIRST_ORIGIN = 20
SLIDING_WINDOW = 20


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without a scipy import at call site."""
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 4:
        return float("nan")
    from scipy.stats import spearmanr

    return float(spearmanr(a[ok], b[ok]).statistic)


def main() -> None:
    cfg = load_config()
    device = get_device()
    data = load_processed(cfg)
    last_step = int(data.time_step.max())

    logger.info("Rolling-origin evaluation on %s", describe_device(device))
    logger.info("models=%s seeds=%s max_horizon=%d val_steps=%d stride=%d",
                list(MODELS), list(SEEDS), MAX_HORIZON, VAL_STEPS, STRIDE)

    all_rows: list[dict] = []
    for scheme in ("expanding", "sliding"):
        origins = list(make_origins(
            scheme, FIRST_ORIGIN, last_step, STRIDE, MAX_HORIZON, VAL_STEPS,
            window=SLIDING_WINDOW,
        ))
        logger.info("=" * 88)
        logger.info("SCHEME: %s | %d origins", scheme.upper(), len(origins))
        logger.info("=" * 88)

        for origin in origins:
            for seed in SEEDS:
                rows = run_origin(data, cfg, origin, MODELS, seed, device)
                all_rows.extend(rows)
            done = [r for r in all_rows if r["scheme"] == scheme and r["origin"] == origin.val_hi]
            if done:
                rf = [r for r in done if r["model"] == "random_forest"]
                logger.info(
                    "origin %2d | train %2d-%2d (n=%5d) | horizons %s | RF in-regime PR-AUC %.3f",
                    origin.val_hi, origin.train_lo, origin.train_hi,
                    rf[0]["n_train"] if rf else 0, list(origin.horizons),
                    rf[0]["in_regime_pr_auc"] if rf else float("nan"),
                )

    if not all_rows:
        raise RuntimeError("No rolling-origin folds produced results.")

    # ---------------------------------------------------------------- horizon decay
    logger.info("=" * 88)
    logger.info("PERFORMANCE VS PREDICTION HORIZON (within-origin, so training size is fixed)")
    logger.info("=" * 88)

    horizon_summary: dict[str, dict[int, dict]] = {}
    for scheme in ("expanding", "sliding"):
        logger.info("-- %s --", scheme)
        logger.info("%-22s %8s %10s %10s %10s %10s", "MODEL", "HORIZON", "PR-AUC",
                    "LIFT/RAND", "RETENTION", "F1")
        for model in MODELS:
            for h in range(1, MAX_HORIZON + 1):
                sel = [r for r in all_rows
                       if r["scheme"] == scheme and r["model"] == model and r["horizon"] == h]
                if not sel:
                    continue
                pr = np.array([r["eval_pr_auc"] for r in sel], dtype=float)
                lift = np.array([r["eval_pr_auc_lift_over_random"] for r in sel], dtype=float)
                ret = np.array([r["pr_auc_retention"] for r in sel], dtype=float)
                f1 = np.array([r["eval_f1"] for r in sel], dtype=float)
                horizon_summary.setdefault(f"{scheme}/{model}", {})[h] = {
                    "n_folds": len(sel),
                    "pr_auc_mean": float(np.nanmean(pr)),
                    "pr_auc_std": float(np.nanstd(pr)),
                    "lift_over_random_mean": float(np.nanmean(lift)),
                    "pr_auc_retention_mean": float(np.nanmean(ret)),
                    "f1_mean": float(np.nanmean(f1)),
                }
                logger.info("%-22s %8d %10.4f %10.2f %10.3f %10.4f",
                            model, h, np.nanmean(pr), np.nanmean(lift),
                            np.nanmean(ret), np.nanmean(f1))

    # ------------------------------------------------------ drift vs degradation
    logger.info("=" * 88)
    logger.info("DRIFT MAGNITUDE VS PERFORMANCE DEGRADATION")
    logger.info("=" * 88)
    correlations = {}
    for model in MODELS:
        sel = [r for r in all_rows if r["model"] == model]
        drift = np.array([r["drift_mean_abs_standardised_shift"] for r in sel], dtype=float)
        retention = np.array([r["pr_auc_retention"] for r in sel], dtype=float)
        lift = np.array([r["eval_pr_auc_lift_over_random"] for r in sel], dtype=float)
        rho_ret = spearman(drift, retention)
        rho_lift = spearman(drift, lift)
        correlations[model] = {
            "spearman_drift_vs_pr_auc_retention": rho_ret,
            "spearman_drift_vs_lift_over_random": rho_lift,
            "n_points": int(len(sel)),
        }
        logger.info("%-22s rho(drift, retention) = %+.3f | rho(drift, lift) = %+.3f | n=%d",
                    model, rho_ret, rho_lift, len(sel))

    # Horizon is the cleaner covariate: correlate it directly.
    for model in MODELS:
        sel = [r for r in all_rows if r["model"] == model]
        h = np.array([r["horizon"] for r in sel], dtype=float)
        ret = np.array([r["pr_auc_retention"] for r in sel], dtype=float)
        rho = spearman(h, ret)
        correlations[model]["spearman_horizon_vs_pr_auc_retention"] = rho
        logger.info("%-22s rho(horizon, retention) = %+.3f", model, rho)

    # The positive drift/retention sign is not causally credible at face value,
    # so test the obvious confound (prevalence) rather than asserting it.
    logger.info("-" * 88)
    logger.info("IS THE DRIFT/RETENTION SIGN A PREVALENCE CONFOUND?")
    for model in MODELS:
        sel = [r for r in all_rows if r["model"] == model]
        drift = np.array([r["drift_mean_abs_standardised_shift"] for r in sel], dtype=float)
        ret = np.array([r["pr_auc_retention"] for r in sel], dtype=float)
        prev = np.array([r["eval_prevalence"] for r in sel], dtype=float)
        ok = ~(np.isnan(drift) | np.isnan(ret) | np.isnan(prev))

        def _rank(a):
            return np.argsort(np.argsort(a)).astype(float)

        dr, rr, pr_ = _rank(drift[ok]), _rank(ret[ok]), _rank(prev[ok])
        res_d = dr - np.polyval(np.polyfit(pr_, dr, 1), pr_)
        res_r = rr - np.polyval(np.polyfit(pr_, rr, 1), pr_)
        partial = float(np.corrcoef(res_d, res_r)[0, 1])

        correlations[model].update({
            "spearman_drift_vs_prevalence": spearman(drift, prev),
            "spearman_prevalence_vs_retention": spearman(prev, ret),
            "partial_spearman_drift_vs_retention_given_prevalence": partial,
        })
        logger.info(
            "%-22s rho(drift,prev)=%+.3f rho(prev,ret)=%+.3f | partial(drift,ret|prev)=%+.3f",
            model, correlations[model]["spearman_drift_vs_prevalence"],
            correlations[model]["spearman_prevalence_vs_retention"], partial,
        )
    logger.info("A partial correlation that does NOT collapse toward zero means the "
                "positive sign is not a prevalence artefact.")

    # ------------------------------------------------------- expanding vs sliding
    logger.info("=" * 88)
    logger.info("DOES MORE HISTORY HELP? (expanding vs sliding at matched origins)")
    logger.info("=" * 88)
    scheme_compare = {}
    for model in MODELS:
        exp = defaultdict(list)
        sli = defaultdict(list)
        for r in all_rows:
            if r["model"] != model:
                continue
            key = (r["origin"], r["horizon"])
            (exp if r["scheme"] == "expanding" else sli)[key].append(r["eval_pr_auc"])
        shared = set(exp) & set(sli)
        if not shared:
            continue
        deltas = [np.nanmean(exp[k]) - np.nanmean(sli[k]) for k in shared]
        scheme_compare[model] = {
            "n_matched_folds": len(shared),
            "mean_pr_auc_delta_expanding_minus_sliding": float(np.nanmean(deltas)),
            "std": float(np.nanstd(deltas)),
        }
        logger.info("%-22s expanding - sliding PR-AUC: %+.4f (+/- %.4f) over %d matched folds",
                    model, np.nanmean(deltas), np.nanstd(deltas), len(shared))

    # ------------------------------------------------------------------ figures
    figures = results_path(cfg, "figures", "_").parent
    plot_rolling_origin(all_rows, MODELS, figures / "rolling_origin_prauc.png")
    plot_horizon_decay(horizon_summary, MODELS, figures / "horizon_decay.png")
    plot_drift_vs_degradation(all_rows, MODELS, figures / "drift_vs_degradation.png")

    save_json(
        {
            "protocol": {
                "schemes": ["expanding", "sliding"],
                "sliding_window_steps": SLIDING_WINDOW,
                "first_origin": FIRST_ORIGIN,
                "stride": STRIDE,
                "max_horizon": MAX_HORIZON,
                "validation_steps": VAL_STEPS,
                "models": list(MODELS),
                "seeds": list(SEEDS),
                "note": (
                    "Horizons are scored separately, never pooled. Within an origin the "
                    "training set is identical across horizons, so horizon effects are "
                    "free of training-size confounding. The sliding scheme additionally "
                    "holds training size constant across origins."
                ),
            },
            "folds": all_rows,
            "horizon_summary": horizon_summary,
            "correlations": correlations,
            "expanding_vs_sliding": scheme_compare,
        },
        results_path(cfg, "metrics", "rolling_origin.json"),
    )
    logger.info("Step 6b complete - %d fold/horizon/model records.", len(all_rows))


if __name__ == "__main__":
    main()
