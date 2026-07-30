"""Step 11 - adversarial audit of the validation -> test collapse.

The gap between validation (RF PR-AUC 0.919) and test (0.053) is large enough
that it must be *explained*, not asserted. This script tries to falsify the
"honest temporal drift" story by hunting for the alternatives:

A. Label / index misalignment       - are predictions scored against the right rows?
B. Preprocessing fitted on future   - does the scaler see val/test statistics?
C. Duplicate / near-duplicate rows  - does train memorisation transfer to val?
D. Feature drift                    - do the inputs themselves move at step 43?
E. Sanity controls                  - shuffled labels, train-on-val
F. Prevalence vs difficulty         - is the collapse just the base-rate change?

Every check either exonerates the pipeline or names a real problem.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.config import load_config, results_path
from src.data_loader import load_processed
from src.temporal_split import standardize_features
from src.utils import get_logger, save_json, set_seed

logger = get_logger("11_audit")

findings: dict[str, object] = {}


def section(title: str) -> None:
    logger.info("=" * 84)
    logger.info(title)
    logger.info("=" * 84)


def main() -> None:
    cfg = load_config()
    set_seed(cfg.seed)
    data = load_processed(cfg)

    y = data.y.numpy()
    t = data.time_step.numpy()
    train_idx = np.where(data.train_mask.numpy())[0]
    val_idx = np.where(data.val_mask.numpy())[0]
    test_idx = np.where(data.test_mask.numpy())[0]
    x_raw = data.x.numpy()

    # ---------------------------------------------------------------- A. alignment
    section("A. LABEL / INDEX ALIGNMENT")
    # Independently re-read the raw CSVs and confirm row i of x still corresponds
    # to tx_id[i] and to that txId's class in the source file.
    import pandas as pd
    from pathlib import Path

    raw = Path(cfg.paths["raw_dir"])
    classes = pd.read_csv(raw / "elliptic_txs_classes.csv", dtype={"txId": np.int64, "class": str})
    label_map = {"1": 1, "2": 0, "unknown": -1}
    truth = dict(zip(classes["txId"].to_numpy(), classes["class"].map(label_map).to_numpy()))

    tx = data.tx_id.numpy()
    rng = np.random.default_rng(0)
    probe = rng.choice(len(tx), size=5000, replace=False)
    mismatches = int(sum(1 for i in probe if truth.get(int(tx[i]), -1) != int(y[i])))
    logger.info("Random 5000-row re-check of txId -> label: %d mismatches", mismatches)

    # Confirm the feature row also matches the source file for a few transactions.
    head = pd.read_csv(raw / "elliptic_txs_features.csv", header=None, nrows=2000)
    src_tx = head[0].to_numpy(dtype=np.int64)
    src_feat = head.iloc[:, 2:].to_numpy(dtype=np.float32)
    feat_mismatch = int(sum(
        1 for r in range(len(src_tx))
        if not np.allclose(src_feat[r], x_raw[r], atol=1e-5) or int(tx[r]) != int(src_tx[r])
    ))
    logger.info("First 2000 feature rows match the source CSV: %d mismatches", feat_mismatch)
    findings["A_label_mismatches"] = mismatches
    findings["A_feature_row_mismatches"] = feat_mismatch

    # ------------------------------------------------------- B. preprocessing leak
    section("B. PREPROCESSING FITTED ON FUTURE DATA?")
    scaled = standardize_features(data)
    train_mean = float(scaled[data.train_mask].mean())
    train_std = float(scaled[data.train_mask].std(unbiased=False))
    val_mean = float(scaled[data.val_mask].mean())
    test_mean = float(scaled[data.test_mask].mean())
    logger.info("Scaled train mean/std : %+.6f / %.6f  (must be ~0 / ~1)", train_mean, train_std)
    logger.info("Scaled val   mean     : %+.6f  (should NOT be ~0 if fitted on train only)", val_mean)
    logger.info("Scaled test  mean     : %+.6f", test_mean)
    train_only = abs(train_mean) < 1e-4 and abs(train_std - 1) < 1e-3 and abs(val_mean) > 1e-3
    logger.info("VERDICT: scaler fitted on train only -> %s", train_only)
    findings["B_scaler_train_only"] = bool(train_only)
    findings["B_scaled_means"] = {"train": train_mean, "val": val_mean, "test": test_mean}

    # ------------------------------------------------------------- C. duplicates
    section("C. DUPLICATE / NEAR-DUPLICATE FEATURE ROWS ACROSS PERIODS")
    # Exact duplicates via row hashing.
    view = np.ascontiguousarray(x_raw).view([("", x_raw.dtype)] * x_raw.shape[1])
    _, first, counts = np.unique(view.ravel(), return_index=True, return_counts=True)
    n_dup_rows = int((counts > 1).sum())
    logger.info("Distinct feature vectors sharing an exact duplicate: %d", n_dup_rows)

    # Do any train rows appear verbatim in val or test?
    def row_keys(idx):
        return set(map(bytes, np.ascontiguousarray(x_raw[idx]).view(np.uint8)
                       .reshape(len(idx), -1)))

    train_keys = row_keys(train_idx)
    val_overlap = len(train_keys & row_keys(val_idx))
    test_overlap = len(train_keys & row_keys(test_idx))
    logger.info("Train feature rows also present in validation: %d", val_overlap)
    logger.info("Train feature rows also present in test      : %d", test_overlap)
    findings["C_exact_duplicate_rows_global"] = n_dup_rows
    findings["C_train_rows_in_val"] = val_overlap
    findings["C_train_rows_in_test"] = test_overlap

    # -------------------------------------------------------------- D. drift
    section("D. FEATURE DRIFT ACROSS THE SPLIT BOUNDARY")
    # Per-feature standardised mean shift, train -> val -> test.
    tr_mu, tr_sd = x_raw[train_idx].mean(0), x_raw[train_idx].std(0) + 1e-9
    val_shift = np.abs((x_raw[val_idx].mean(0) - tr_mu) / tr_sd)
    test_shift = np.abs((x_raw[test_idx].mean(0) - tr_mu) / tr_sd)
    logger.info("Mean |standardised shift| vs train: val %.4f | test %.4f",
                val_shift.mean(), test_shift.mean())
    logger.info("Features shifted > 0.5 sd: val %d/165 | test %d/165",
                int((val_shift > 0.5).sum()), int((test_shift > 0.5).sum()))
    logger.info("Max shift: val %.3f (feat #%d) | test %.3f (feat #%d)",
                val_shift.max(), int(val_shift.argmax()),
                test_shift.max(), int(test_shift.argmax()))

    # A domain classifier: can a model tell train from test using features alone?
    # High AUC == strong covariate shift.
    def domain_auc(idx_a, idx_b, seed=0):
        xa, xb = x_raw[idx_a], x_raw[idx_b]
        xs = np.vstack([xa, xb])
        ys = np.concatenate([np.zeros(len(xa)), np.ones(len(xb))])
        perm = np.random.default_rng(seed).permutation(len(ys))
        xs, ys = xs[perm], ys[perm]
        cut = int(0.7 * len(ys))
        clf = RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=seed)
        clf.fit(xs[:cut], ys[:cut])
        return float(roc_auc_score(ys[cut:], clf.predict_proba(xs[cut:])[:, 1]))

    auc_tv = domain_auc(train_idx, val_idx)
    auc_tt = domain_auc(train_idx, test_idx)
    logger.info("Domain-classifier AUC train vs val : %.4f", auc_tv)
    logger.info("Domain-classifier AUC train vs test: %.4f  (0.5 = indistinguishable)", auc_tt)
    findings["D_mean_shift"] = {"val": float(val_shift.mean()), "test": float(test_shift.mean())}
    findings["D_domain_auc"] = {"train_vs_val": auc_tv, "train_vs_test": auc_tt}

    # ------------------------------------------------------- E. sanity controls
    section("E. SANITY CONTROLS")
    xs = standardize_features(data).numpy()

    # E1: shuffled training labels must destroy validation performance.
    y_shuf = y.copy()
    perm = np.random.default_rng(1).permutation(len(train_idx))
    y_shuf[train_idx] = y[train_idx][perm]
    clf = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                 n_jobs=-1, random_state=0)
    clf.fit(xs[train_idx], y_shuf[train_idx])
    shuf_val = float(average_precision_score(y[val_idx], clf.predict_proba(xs[val_idx])[:, 1]))
    logger.info("E1 shuffled-label RF -> val PR-AUC %.4f (val prevalence %.4f)",
                shuf_val, y[val_idx].mean())

    # E2: real labels, same config -> the number we actually rely on.
    clf = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                 n_jobs=-1, random_state=0)
    clf.fit(xs[train_idx], y[train_idx])
    real_val = float(average_precision_score(y[val_idx], clf.predict_proba(xs[val_idx])[:, 1]))
    real_test = float(average_precision_score(y[test_idx], clf.predict_proba(xs[test_idx])[:, 1]))
    logger.info("E2 real-label RF     -> val PR-AUC %.4f | test PR-AUC %.4f", real_val, real_test)

    # E3: train ON the test window (oracle). If test is learnable at all, this
    # should be high. If it stays low, the window is intrinsically hard.
    cut = len(test_idx) // 2
    order = np.random.default_rng(2).permutation(len(test_idx))
    a, b = test_idx[order[:cut]], test_idx[order[cut:]]
    clf = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                 n_jobs=-1, random_state=0)
    clf.fit(xs[a], y[a])
    oracle = float(average_precision_score(y[b], clf.predict_proba(xs[b])[:, 1]))
    logger.info("E3 oracle RF trained INSIDE test window -> held-out test PR-AUC %.4f "
                "(prevalence %.4f)", oracle, y[b].mean())
    findings["E_shuffled_label_val_pr_auc"] = shuf_val
    findings["E_real_val_pr_auc"] = real_val
    findings["E_real_test_pr_auc"] = real_test
    findings["E_oracle_within_test_pr_auc"] = oracle

    # ---------------------------------------------- F. prevalence vs difficulty
    section("F. IS THE COLLAPSE JUST THE BASE-RATE CHANGE?")
    # Subsample validation down to the test illicit rate and re-score. If val
    # PR-AUC survives, the drop is genuine difficulty, not prevalence arithmetic.
    clf = RandomForestClassifier(n_estimators=150, class_weight="balanced",
                                 n_jobs=-1, random_state=0)
    clf.fit(xs[train_idx], y[train_idx])
    p_val = clf.predict_proba(xs[val_idx])[:, 1]
    yv = y[val_idx]
    target = float(y[test_idx].mean())

    pos = np.where(yv == 1)[0]
    neg = np.where(yv == 0)[0]
    keep_pos = max(int(round(target * len(neg) / (1 - target))), 1)
    scores = []
    for s in range(20):
        sel = np.concatenate([
            np.random.default_rng(s).choice(pos, size=min(keep_pos, len(pos)), replace=False),
            neg,
        ])
        scores.append(average_precision_score(yv[sel], p_val[sel]))
    logger.info("Validation PR-AUC re-scored at the TEST prevalence (%.2f%%): %.4f +/- %.4f",
                100 * target, float(np.mean(scores)), float(np.std(scores)))
    logger.info("Actual test PR-AUC at that prevalence: %.4f", real_test)
    findings["F_val_pr_auc_at_test_prevalence"] = {
        "mean": float(np.mean(scores)), "std": float(np.std(scores)),
        "actual_test_pr_auc": real_test,
    }

    # -------------------------------------------------------------- conclusion
    section("AUDIT CONCLUSION")
    clean = (
        mismatches == 0 and feat_mismatch == 0 and train_only
        and val_overlap == 0 and test_overlap == 0
        and shuf_val < 3 * float(y[val_idx].mean())
    )
    findings["audit_passed"] = bool(clean)
    for line in [
        f"Label/feature alignment errors ....... {mismatches + feat_mismatch}",
        f"Scaler fitted on train only .......... {train_only}",
        f"Train rows leaking into val/test ..... {val_overlap} / {test_overlap}",
        f"Shuffled-label control collapses ..... {shuf_val:.4f} vs real {real_val:.4f}",
        f"Covariate shift (domain AUC test) .... {auc_tt:.4f}",
        f"Within-test oracle PR-AUC ............ {oracle:.4f}",
        f"Val PR-AUC at test prevalence ........ {np.mean(scores):.4f}",
        "",
        f"NO LEAKAGE DETECTED: {clean}",
    ]:
        logger.info("%s", line)

    save_json(findings, results_path(cfg, "metrics", "leakage_audit.json"))
    logger.info("Step 11 complete.")


if __name__ == "__main__":
    main()
