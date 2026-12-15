"""Evaluation of candidate designs against (CL, CD) targets.

Every candidate is re-evaluated with NeuralFoil. A candidate *succeeds* when it is
geometrically valid, NeuralFoil is confident (our stand-in for "converged"),
|CL - CL*| <= CL_TOL and |CD - CD*| / CD* <= CD_RTOL. Invalid or low-confidence
candidates count as failures.
"""
import numpy as np

from . import aero, geometry

CL_TOL = 0.05
CD_RTOL = 0.10
TMAX_RANGE = (0.04, 0.25)   # same thickness range as the data filter


def evaluate_candidates(X, CL_t, CD_t):
    """X: (T, K, 18) candidates for T targets; CL_t, CD_t: (T,).

    Returns per-candidate arrays of shape (T, K)."""
    T, K, D = X.shape
    flat = X.reshape(T * K, D)
    lab = aero.evaluate(flat)
    valid = geometry.is_valid(flat, tmax_range=TMAX_RANGE).reshape(T, K)
    conf_ok = (lab["conf"] >= aero.CONFIDENCE_MIN).reshape(T, K)
    CL, CD = lab["CL"].reshape(T, K), lab["CD"].reshape(T, K)
    cl_err = np.abs(CL - CL_t[:, None])
    cd_rel = np.abs(CD - CD_t[:, None]) / CD_t[:, None]
    hit_cl, hit_cd = cl_err <= CL_TOL, cd_rel <= CD_RTOL
    success = valid & conf_ok & hit_cl & hit_cd
    return dict(valid=valid, conf_ok=conf_ok, cl_err=cl_err, cd_rel=cd_rel,
                hit_cl=hit_cl, hit_cd=hit_cd, success=success)


def failure_category(r):
    """One label per candidate, checked in this order."""
    cat = np.full(r["success"].shape, "success", dtype="<U14")
    miss = ~r["success"]
    cat[miss & ~r["hit_cl"] & ~r["hit_cd"]] = "miss_both"
    cat[miss & r["hit_cl"] & ~r["hit_cd"]] = "miss_CD"
    cat[miss & ~r["hit_cl"] & r["hit_cd"]] = "miss_CL"
    cat[miss & ~r["conf_ok"]] = "low_confidence"
    cat[miss & ~r["valid"]] = "invalid"
    return cat


def pairwise_diversity(S):
    """Mean pairwise L2 distance between rows of S (n, P); nan if n < 2."""
    if len(S) < 2:
        return np.nan
    d = np.sqrt(((S[:, None, :] - S[None, :, :]) ** 2).sum(-1))
    return d[np.triu_indices(len(S), 1)].mean()


def summarize(X, r):
    """Scalar metrics for one method on one target set."""
    T, K, _ = X.shape
    shapes = geometry.shape_vector(X.reshape(T * K, -1)).reshape(T, K, -1)
    div_success, div_all = [], []
    for i in range(T):
        div_success.append(pairwise_diversity(shapes[i][r["success"][i]]))
        div_all.append(pairwise_diversity(shapes[i]))
    ok = r["valid"] & r["conf_ok"]
    cat = failure_category(r)
    out = {
        "success_per_sample": r["success"].mean(),
        "success_best_of_K": r["success"].any(axis=1).mean(),
        "valid_rate": r["valid"].mean(),
        "confident_rate": r["conf_ok"].mean(),
        "CL_MAE": r["cl_err"][ok].mean() if ok.any() else np.nan,
        "CD_relMAE": r["cd_rel"][ok].mean() if ok.any() else np.nan,
        "diversity_success": np.nanmean(div_success) if np.isfinite(div_success).any() else np.nan,
        "diversity_all": np.nanmean(div_all) if K > 1 else 0.0,
        "frac_targets_2plus_successes": (r["success"].sum(1) >= 2).mean(),
    }
    for c in ["success", "miss_CL", "miss_CD", "miss_both", "low_confidence", "invalid"]:
        out[f"cat_{c}"] = (cat == c).mean()
    return {k: float(v) for k, v in out.items()}
