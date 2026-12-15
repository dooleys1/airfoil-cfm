"""Re-score every test candidate with real XFOIL and compare with NeuralFoil.

    python scripts/xfoil_check.py --seeds 0 1 2

Candidates are regenerated exactly as in evaluate.py (same seeds and noise).
Methods: retrieval, regression, CFM (w=1) with 32 and with 2 Euler steps.
Target sets: the 200 typical test targets and the 80 withheld targets.
Success under XFOIL = valid geometry + XFOIL converged + same tolerances.
XFOIL is only run on valid geometries (invalid ones fail either way).

Writes results/xfoil/summary.csv, results/xfoil/agreement.json,
report/tables/xfoil.tex and figures/xfoil_vs_neuralfoil.{pdf,png}.
"""
import argparse
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from airfoil_cfm import aero, data, geometry, metrics, xfoil
from evaluate import (cfm_candidates, load_model, regression_candidates,  # noqa: E402
                      retrieval_candidates)

OUT = "results/xfoil"
W = 1.0


def score(X, CL_t, CD_t, cache):
    """NeuralFoil and XFOIL success for candidates X (T, K, 18)."""
    T, K, D = X.shape
    flat = X.reshape(T * K, D)
    valid = geometry.is_valid(flat, tmax_range=metrics.TMAX_RANGE)
    nf = aero.evaluate(flat)

    # XFOIL on valid designs, with a cache so repeated designs (retrieval) run once
    keys = [x.tobytes() for x in flat]
    todo = sorted({k for k, v in zip(keys, valid) if v and k not in cache})
    if todo:
        res = xfoil.evaluate(np.array([np.frombuffer(k) for k in todo]), workers=12)
        for k, cl, cd, cv in zip(todo, res["CL"], res["CD"], res["converged"]):
            cache[k] = (cl, cd, cv)
    xf = np.array([cache[k] if v else (np.nan, np.nan, False) for k, v in zip(keys, valid)], dtype=float)

    CLt, CDt = np.repeat(CL_t, K), np.repeat(CD_t, K)
    hit = lambda cl, cd: (np.abs(cl - CLt) <= metrics.CL_TOL) & (np.abs(cd - CDt) / CDt <= metrics.CD_RTOL)
    nf_ok = valid & (nf["conf"] >= aero.CONFIDENCE_MIN) & hit(nf["CL"], nf["CD"])
    xf_conv = xf[:, 2].astype(bool)
    with np.errstate(invalid="ignore"):
        xf_ok = valid & xf_conv & hit(xf[:, 0], xf[:, 1])
    return dict(valid=valid, nf_CL=nf["CL"], nf_CD=nf["CD"], nf_conf=nf["conf"], nf_ok=nf_ok,
                xf_CL=xf[:, 0], xf_CD=xf[:, 1], xf_conv=xf_conv, xf_ok=xf_ok, T=T, K=K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    d = data.load()
    Xtr, Ctr, _ = data.split_arrays(d, "train")
    tg = np.load("results/eval/targets.npz")
    sets = {t: (tg[f"{t}_C"], tg[f"{t}_CL"], tg[f"{t}_CD"]) for t in ["test", "withheld"]}
    norm0 = data.Normalizer(Xtr, Ctr)

    cache, rows, pooled = {}, [], []
    t0 = time.time()
    for tset, (C, CL_t, CD_t) in sets.items():
        jobs = [("retrieval", -1, lambda: retrieval_candidates(norm0, Xtr, Ctr, C)[0])]
        for seed in args.seeds:
            reg, rn = load_model(f"results/regression_seed{seed}")
            cfm, cn = load_model(f"results/cfm_seed{seed}")
            jobs += [
                ("regression", seed, lambda reg=reg, rn=rn: regression_candidates(reg, rn, C)[0]),
                ("cfm_w1_32steps", seed, lambda cfm=cfm, cn=cn, s=seed: cfm_candidates(cfm, cn, C, W, 32, s)[0]),
                ("cfm_w1_2steps", seed, lambda cfm=cfm, cn=cn, s=seed: cfm_candidates(cfm, cn, C, W, 2, s)[0]),
            ]
        for method, seed, make in jobs:
            X = make()
            r = score(X, CL_t, CD_t, cache)
            T, K = r["T"], r["K"]
            nf_ok, xf_ok = r["nf_ok"].reshape(T, K), r["xf_ok"].reshape(T, K)
            v = r["valid"]
            rows.append(dict(
                method=method, seed=seed, targets=tset,
                nf_success_per_sample=nf_ok.mean(), xf_success_per_sample=xf_ok.mean(),
                nf_success_best_of_K=nf_ok.any(1).mean(), xf_success_best_of_K=xf_ok.any(1).mean(),
                xf_converged_given_valid=r["xf_conv"][v].mean() if v.any() else np.nan,
                agree=(r["nf_ok"] == r["xf_ok"]).mean(),
            ))
            both = v & r["xf_conv"]
            pooled.append(pd.DataFrame(dict(
                method=method, targets=tset, nf_CL=r["nf_CL"][both], xf_CL=r["xf_CL"][both],
                nf_CD=r["nf_CD"][both], xf_CD=r["xf_CD"][both], nf_conf=r["nf_conf"][both])))
            print(f"{tset:8s} {method:15s} seed {seed:2d}: NF {nf_ok.mean():.3f}  XFOIL {xf_ok.mean():.3f}"
                  f"  ({len(cache)} XFOIL runs so far, {time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/summary.csv", index=False)
    P = pd.concat(pooled)
    P.to_csv(f"{OUT}/pointwise.csv.gz", index=False)

    dcl = np.abs(P.nf_CL - P.xf_CL)
    dcd = np.abs(P.nf_CD - P.xf_CD) / P.xf_CD
    agreement = {
        "xfoil_runs": len(cache),
        "pairs_compared": int(len(P)),
        "CL_abs_diff_median": float(dcl.median()), "CL_abs_diff_p95": float(dcl.quantile(0.95)),
        "CD_rel_diff_median": float(dcd.median()), "CD_rel_diff_p95": float(dcd.quantile(0.95)),
        "frac_CL_diff_within_tol": float((dcl <= metrics.CL_TOL).mean()),
        "frac_CD_diff_within_tol": float((dcd <= metrics.CD_RTOL).mean()),
        "by_method": {m: {"CL_abs_diff_median": float(dcl[P.method == m].median()),
                          "CD_rel_diff_median": float(dcd[P.method == m].median())}
                      for m in P.method.unique()},
        "seconds": time.time() - t0,
    }
    json.dump(agreement, open(f"{OUT}/agreement.json", "w"), indent=2)
    print(json.dumps(agreement, indent=2))

    # ---- figure: NeuralFoil vs XFOIL on generated designs ----
    plt.rcParams.update({"font.size": 8, "font.family": "serif"})
    fig, ax = plt.subplots(1, 2, figsize=(5.6, 2.5))
    sub = P.sample(min(len(P), 20000), random_state=0)
    cols = {"retrieval": "#55A868", "regression": "#7F7F7F", "cfm_w1_32steps": "#4C72B0",
            "cfm_w1_2steps": "#8172B2"}
    for m, col in cols.items():
        s = sub[sub.method == m]
        ax[0].scatter(s.xf_CL, s.nf_CL, s=1, alpha=0.3, color=col, label=m, rasterized=True)
        ax[1].scatter(s.xf_CD * 1e4, s.nf_CD * 1e4, s=1, alpha=0.3, color=col, rasterized=True)
    for a, lab in zip(ax, [r"$C_L$", r"$C_D$ (counts)"]):
        lo, hi = a.get_xlim()
        a.plot([lo, hi], [lo, hi], "k-", lw=0.6)
        a.set_xlabel(f"XFOIL {lab}"); a.set_ylabel(f"NeuralFoil {lab}")
    ax[0].legend(fontsize=6, markerscale=5, frameon=False)
    fig.tight_layout()
    os.makedirs("report/figures", exist_ok=True)
    fig.savefig("figures/xfoil_vs_neuralfoil.png", dpi=200)
    fig.savefig("report/figures/xfoil_vs_neuralfoil.pdf", dpi=200)

    # ---- LaTeX table ----
    names = {"retrieval": "Retrieval ($k{=}32$)", "regression": "MSE regression",
             "cfm_w1_32steps": "CFM, $w=1$, 32 steps", "cfm_w1_2steps": "CFM, $w=1$, 2 steps"}
    lines = []
    for m in names:
        cells = []
        for tset in ["test", "withheld"]:
            f = df[(df.method == m) & (df.targets == tset)]
            for col in ["nf_success_per_sample", "xf_success_per_sample", "xf_success_best_of_K"]:
                mu, sd = f[col].mean(), f[col].std()
                cells.append(f"{100 * mu:.1f}" + ("" if np.isnan(sd) or sd < 1e-9 else rf" $\pm$ {100 * sd:.1f}"))
        lines.append(names[m] + " & " + " & ".join(cells) + r" \\")
    open("report/tables/xfoil.tex", "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
