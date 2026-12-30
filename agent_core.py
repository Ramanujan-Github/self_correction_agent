"""
agent_core.py — the Self-Correction Agent as importable functions (version 1).

Same logic as self_correction_agent.py, with three changes:
  1. No print statements: every function RETURNS its results, so the UI can display them.
  2. New: confusion matrices for outlier detection (overall and per column).
  3. New: run_pipeline() runs stages 2-5 in one call; evaluate() runs stage 6.
"""
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 42
STRATEGIES = ["mean", "median", "knn", "iterative"]


# ---------------------------------------------------------------------
# STAGE 1: inject errors (demo mode only: needs clean data)
# ---------------------------------------------------------------------
def inject_errors(clean, missing_rate=0.05, outlier_rate=0.02,
                  exclude=(), seed=SEED):
    rng = np.random.default_rng(seed)
    dirty = clean.copy()
    mask = pd.DataFrame("", index=clean.index, columns=clean.columns)

    for col in clean.columns:
        if col in exclude:
            continue
        n = len(clean)
        already_missing = clean[col].isna().to_numpy()
        numeric = (pd.api.types.is_numeric_dtype(clean[col])
                   and not pd.api.types.is_bool_dtype(clean[col]))
        if numeric:
            dirty[col] = dirty[col].astype(float)

        hit = (rng.random(n) < missing_rate) & ~already_missing
        dirty.loc[hit, col] = np.nan
        mask.loc[hit, col] = "missing"

        if numeric:
            free = (mask[col] == "").to_numpy() & ~already_missing
            hit = (rng.random(n) < outlier_rate) & free
            mu, sd = clean[col].mean(), clean[col].std()
            k = rng.uniform(5, 10, size=hit.sum())
            sign = rng.choice([-1, 1], size=hit.sum())
            dirty.loc[hit, col] = mu + sign * k * sd
            mask.loc[hit, col] = "outlier"

    return dirty, mask


# ---------------------------------------------------------------------
# STAGE 2: profile
# ---------------------------------------------------------------------
def bowley_skew(s):
    q1, q2, q3 = s.quantile([0.25, 0.5, 0.75])
    return 0.0 if q3 == q1 else (q3 + q1 - 2 * q2) / (q3 - q1)


def profile_columns(X, skew_threshold=0.1):
    rows = []
    for col in X.columns:
        s = X[col].dropna()
        skew = bowley_skew(s)
        skewed = abs(skew) > skew_threshold
        queue = (["median", "knn", "iterative", "mean"] if skewed
                 else ["mean", "knn", "iterative", "median"])
        rows.append({"column": col,
                     "missing_rate": round(X[col].isna().mean(), 3),
                     "bowley_skew": round(skew, 3),
                     "skewed": skewed,
                     "queue": queue})
    return pd.DataFrame(rows).set_index("column")


# ---------------------------------------------------------------------
# STAGE 3: detect
# ---------------------------------------------------------------------
def robust_z(X):
    scale = (X.quantile(0.75) - X.quantile(0.25)) / 1.349
    scale = scale.replace(0, np.nan)
    return ((X - X.median()) / scale).abs()


def detect_anomalies(X, contamination=0.15, z_cell=3.5, z_hard=8.0, seed=SEED):
    X_filled = X.fillna(X.median())
    iso = IsolationForest(n_estimators=200, contamination=contamination,
                          random_state=seed)
    row_flag = iso.fit_predict(X_filled) == -1

    z = robust_z(X).to_numpy()
    cells = ((z > z_cell) & row_flag[:, None]) | (z > z_hard)
    return pd.DataFrame(cells, index=X.index, columns=X.columns), row_flag


# ---------------------------------------------------------------------
# CLEAN-DATA GUARD (new): verify flags, then decide if cleaning is needed
# ---------------------------------------------------------------------
def impossible_values(X, share=0.95, z_far=3.5):
    """Cells whose SIGN is impossible for their column.

    If at least 95% of a column's values share one sign (positive or negative),
    a value of the opposite sign that is also far from the median (robust z >
    3.5) can't be real: a negative population, a negative house age, or a
    positive longitude in California. Codes like -999 are caught the same way.
    The 'far' test protects columns that genuinely dip just past zero.
    """
    z = robust_z(X)
    out = pd.DataFrame(False, index=X.index, columns=X.columns)
    for col in X.columns:
        s = X[col].dropna()
        if s.empty:
            continue
        if (s > 0).mean() >= share:
            out[col] = (X[col] < 0) & (z[col] > z_far)
        elif (s < 0).mean() >= share:
            out[col] = (X[col] > 0) & (z[col] > z_far)
    return out


def _code_like(v):
    """99, 999, 9999, -99, -999 ... the usual 'no data' placeholders."""
    a = abs(v)
    return a >= 99 and float(a).is_integer() and set(str(int(a))) == {"9"}


def repeated_extremes(X, z_hard=8.0, min_share=0.01):
    """Placeholder codes: extreme values that are either code-like (9999,
    -999 ...) and appear 2+ times, or that repeat in 1%+ of rows. Genuine extreme
    values almost never repeat that often (a real AveBedrms of exactly 2.0 can
    repeat a few times, which is why a small repeat count alone isn't enough)."""
    z = robust_z(X)
    out = pd.DataFrame(False, index=X.index, columns=X.columns)
    for col in X.columns:
        counts = X[col].where(z[col] > z_hard).dropna().value_counts()
        codes = [v for v, n in counts.items()
                 if (n >= 2 and _code_like(v)) or n >= min_share * len(X)]
        if codes:
            out[col] = X[col].isin(codes)
    return out


def verify_flags(X, cell_flag, verify_z=8.0, seed=SEED):
    """Second opinion on every flagged cell (cuts false alarms).

    For each column, a gradient-boosting model learns to predict it from the
    OTHER columns, using only unflagged values. A flag is kept only if the value
    is far from what the rest of its row predicts (residual robust z > verify_z).
    A genuinely big house has big rooms AND big bedrooms, so the row agrees and
    the flag is dropped; an injected error disagrees with its row, so it stays.
    Impossible values and placeholder codes are always kept.
    """
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import cross_val_predict

    hard = impossible_values(X) | repeated_extremes(X)
    Xm = X.mask(cell_flag | hard)
    keep = cell_flag & hard
    residual_z = pd.DataFrame(np.nan, index=X.index, columns=X.columns)

    for col in X.columns:
        check = (cell_flag[col] & ~hard[col]).to_numpy()
        if not check.any():
            continue
        others, y = Xm.drop(columns=col), Xm[col]
        train = y.notna().to_numpy()
        model = HistGradientBoostingRegressor(max_iter=150, random_state=seed)
        oof = cross_val_predict(model, others[train], y[train], cv=3)
        res = y[train].to_numpy() - oof
        scale = 1.4826 * np.median(np.abs(res - np.median(res)))
        if scale == 0:
            scale = np.std(res) or 1.0
        model.fit(others[train], y[train])
        rz = np.abs(X.loc[check, col].to_numpy()
                    - model.predict(others[check])) / scale
        residual_z.loc[check, col] = rz
        keep.loc[check, col] = rz > verify_z

    return keep | (hard & X.notna()), residual_z


def clean_check(X, cell_flag, verified):
    """Decide what the data needs, from evidence only.

    - blanks                         -> fill them
    - impossible values / codes      -> evidence of corrupted values, so the
                                        verified outlier flags are erased and refilled
    - neither                        -> the data is clean: change nothing

    Unusual-but-possible values are NOT evidence on their own: real data has
    genuine extremes, and erasing them would damage clean data. They are listed
    for a human to review instead.
    """
    blanks = int(X.isna().values.sum())
    impossible = int(impossible_values(X).values.sum())
    codes = int(repeated_extremes(X).values.sum())
    if blanks + impossible + codes == 0:
        mode = "clean"
        verdict = ("CLEAN: no blanks, impossible values or placeholder codes. "
                   "No changes made.")
    elif impossible + codes == 0:
        mode = "blanks_only"
        verdict = (f"BLANKS ONLY: {blanks:,} blank cells, but no evidence of wrong "
                   "values. Filling the blanks; no existing value is changed.")
    else:
        mode = "damaged"
        verdict = (f"DAMAGE FOUND: {blanks:,} blanks, {impossible:,} impossible "
                   f"values, {codes:,} placeholder codes. Erasing verified "
                   "outliers and filling all gaps.")
    return {"blanks": blanks, "impossible": impossible, "codes": codes,
            "flagged_v1": int(cell_flag.values.sum()),
            "flagged_verified": int(verified.values.sum()),
            "mode": mode, "is_clean": mode == "clean", "verdict": verdict}


# ---------------------------------------------------------------------
# STAGE 4: imputers
# ---------------------------------------------------------------------
def run_imputer(name, X, seed=SEED):
    if name in ("mean", "median"):
        out = SimpleImputer(strategy=name).fit_transform(X)
        return pd.DataFrame(out, index=X.index, columns=X.columns)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    if name == "knn":
        imp = KNNImputer(n_neighbors=5)
    elif name == "iterative":
        imp = IterativeImputer(max_iter=10, random_state=seed)
    else:
        raise ValueError(f"unknown strategy: {name}")
    out = scaler.inverse_transform(imp.fit_transform(Xs))
    return pd.DataFrame(out, index=X.index, columns=X.columns)


# ---------------------------------------------------------------------
# STAGE 5: self-correction
# ---------------------------------------------------------------------
def make_validation_frame(X, frac=0.05, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    hide = (rng.random(X.shape) < frac) & X.notna().to_numpy()
    hide = pd.DataFrame(hide, index=X.index, columns=X.columns)
    return X.mask(hide), hide


def nrmse(pred, true):
    sd = true.std()
    rmse = np.sqrt(np.mean((pred - true) ** 2))
    return rmse / sd if sd > 0 else rmse


def self_correct(X, profile, min_gain=0.02, max_out_of_range=0.01,
                 holdout_frac=0.05, progress=None):
    """Same two-gate loop as before. Returns (chosen, decision_log, timings).
    `progress` is an optional callback(text) so the UI can show what's running."""
    X_val, hide = make_validation_frame(X, frac=holdout_frac)

    val_runs, timings = {}, {}
    for s in STRATEGIES:
        if progress:
            progress(f"Self-test: running {s}")
        t = time.time()
        val_runs[s] = run_imputer(s, X_val)
        timings[s] = round(time.time() - t, 2)

    log, chosen = [], {}
    for col in X.columns:
        h = hide[col].to_numpy()
        truth = X.loc[h, col].to_numpy()
        lo, hi = X[col].min(), X[col].max()
        best, best_err = None, np.inf

        for step, s in enumerate(profile.loc[col, "queue"], start=1):
            pred = val_runs[s].loc[h, col].to_numpy()
            err = nrmse(pred, truth)
            out_of_range = np.mean((pred < lo) | (pred > hi))

            if out_of_range > max_out_of_range:
                decision = "ROLLBACK: implausible values"
            elif err < best_err * (1 - min_gain):
                decision = "ACCEPT" if best is None else f"ACCEPT (beats {best})"
                best, best_err = s, err
            else:
                decision = f"ROLLBACK: no gain over {best}"

            log.append({"column": col, "step": step, "strategy": s,
                        "val_nrmse": round(err, 4),
                        "out_of_range": round(out_of_range, 3),
                        "decision": decision})

        chosen[col] = best if best is not None else "median"
    return chosen, pd.DataFrame(log), timings


# ---------------------------------------------------------------------
# Stages 2-5 in one call (works on ANY numeric data, no answer key needed)
# ---------------------------------------------------------------------
def run_pipeline(X, contamination=0.15, z_cell=3.5, z_hard=8.0,
                 skew_threshold=0.1, holdout_frac=0.05, min_gain=0.02,
                 max_out_of_range=0.01, guard=True, verify_z=8.0,
                 force_clean=False, progress=None):
    """guard=False reproduces version 1 exactly.
    guard=True adds the clean-data guard: verify flags, and leave the data
    untouched when there is no evidence of damage (unless force_clean)."""
    if progress:
        progress("Profiling columns")
    profile = profile_columns(X, skew_threshold)

    if progress:
        progress("Detecting anomalies")
    cell_flag, row_flag = detect_anomalies(X, contamination, z_cell, z_hard)
    v1_flag, residual_z, health = cell_flag, None, None

    if guard:
        if progress:
            progress("Verifying flags against the rest of each row")
        cell_flag, residual_z = verify_flags(X, cell_flag, verify_z)
        health = clean_check(X, v1_flag, cell_flag)
        if force_clean:
            health["mode"] = "damaged"
            health["verdict"] += " (Forced: erasing verified outliers anyway.)"
        review = cell_flag
        if health["mode"] == "clean":
            return {"profile": profile, "cell_flag": cell_flag & False,
                    "v1_flag": v1_flag, "review": review,
                    "residual_z": residual_z, "row_flag": row_flag,
                    "health": health, "skipped": True, "cleaned": X.copy()}
        if health["mode"] == "blanks_only":
            cell_flag = cell_flag & False   # fill blanks only, keep every value

    to_impute = X.mask(cell_flag)

    chosen, decision_log, timings = self_correct(
        to_impute, profile, min_gain, max_out_of_range, holdout_frac, progress)

    if progress:
        progress("Filling the real blanks")
    final_runs = {s: run_imputer(s, to_impute) for s in STRATEGIES}
    cleaned = to_impute.copy()
    for col, s in chosen.items():
        cleaned[col] = final_runs[s][col]

    return {"profile": profile, "cell_flag": cell_flag, "row_flag": row_flag,
            "v1_flag": v1_flag, "residual_z": residual_z, "health": health,
            "review": review if guard else None, "skipped": False,
            "to_impute": to_impute, "chosen": chosen,
            "decision_log": decision_log, "timings": timings,
            "final_runs": final_runs, "cleaned": cleaned}


def count_changes(original, cleaned, rtol=1e-9):
    """How many observed values the agent changed (clean-data test: ideal is 0)."""
    a, b = original.to_numpy(float), cleaned.to_numpy(float)
    observed = ~np.isnan(a)
    return int((~np.isclose(a, b, rtol=rtol, equal_nan=True) & observed).sum())


# ---------------------------------------------------------------------
# STAGE 6: evaluation (demo mode only: needs the answer key)
# ---------------------------------------------------------------------
def detection_confusion(cell_flag, mask, column=None):
    """2x2 confusion matrix for outlier detection, cell by cell.

    Rows = truth (normal, outlier), columns = prediction (kept, flagged).
    Cells that were injected as MISSING are excluded: they're blank, so
    detection never had a value to judge and they'd inflate the 'normal' count.
    """
    cols = [column] if column else list(cell_flag.columns)
    truth = (mask[cols] == "outlier").to_numpy().ravel()
    pred = cell_flag[cols].to_numpy().ravel()
    observed = (mask[cols] != "missing").to_numpy().ravel()
    return confusion_matrix(truth[observed], pred[observed], labels=[False, True])


def detection_report(cell_flag, mask):
    rows = []
    for col in list(cell_flag.columns) + ["ALL"]:
        cm = detection_confusion(cell_flag, mask, None if col == "ALL" else col)
        tn, fp, fn, tp = cm.ravel()
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"column": col, "TP": int(tp), "FP": int(fp),
                     "FN": int(fn), "TN": int(tn),
                     "precision": round(prec, 3), "recall": round(rec, 3),
                     "f1": round(f1, 3)})
    return pd.DataFrame(rows).set_index("column")


def imputation_report(methods, clean, mask, kinds, features):
    table = {}
    for name, frame in methods.items():
        scores = {}
        for col in features:
            d = mask[col].isin(kinds).to_numpy()
            if not d.any():
                scores[col] = np.nan
                continue
            err = frame.loc[d, col].to_numpy() - clean.loc[d, col].to_numpy()
            scores[col] = np.sqrt(np.mean(err ** 2)) / clean[col].std()
        table[name] = scores
    table = pd.DataFrame(table)
    table.loc["MEAN"] = table.mean()
    return table.round(3)


def evaluate(result, dirty, clean, mask, features):
    methods = {
        "Naive: median, no detection": run_imputer("median", dirty[features]),
        "Detect + median everywhere": result["final_runs"]["median"],
        "Detect + KNN everywhere": result["final_runs"]["knn"],
        "Detect + iterative everywhere": result["final_runs"]["iterative"],
        "Self-correction agent": result["cleaned"],
    }
    return {
        "detection": detection_report(result["cell_flag"], mask),
        "missing_only": imputation_report(methods, clean, mask,
                                          ("missing",), features),
        "end_to_end": imputation_report(methods, clean, mask,
                                        ("missing", "outlier"), features),
    }
