"""Evaluate all trained models and baselines.

    python scripts/evaluate.py --seeds 0 1 2

Protocol
  * Targets: 200 random validation targets (used only to choose the guidance
    weight w*), 200 random typical test targets, and every target in the
    withheld (CL, CD) block.
  * CFM: K=32 samples per target, Euler solver. Sweep w with 32 steps; then,
    at w*, sweep the number of steps. w* and steps* are both chosen on the
    validation targets only.
  * Regression: 1 design per target. Retrieval: the K=32 training designs with
    the nearest normalized condition.
  * Every candidate is re-evaluated with NeuralFoil (src/airfoil_cfm/metrics.py).

Writes results/eval/summary.csv, results/eval/regions.csv,
results/eval/targets.npz and results/eval/candidates_seed0.npz.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd
import torch

from airfoil_cfm import data, metrics
from airfoil_cfm.cfm import sample
from airfoil_cfm.models import Regressor, VelocityField

K = 32
W_GRID = [0.0, 0.5, 1.0, 2.0, 4.0]
STEP_GRID = [1, 2, 4, 8, 16, 32, 64]
DEFAULT_STEPS = 32
N_TARGETS = 200
OUT = "results/eval"


def load_model(run):
    cfg = json.load(open(f"{run}/config.json"))
    norm = data.Normalizer.from_state(json.load(open(f"{run}/normalizer.json")))
    cls = VelocityField if cfg["model"] == "cfm" else Regressor
    m = cls(18, 2, cfg["width"], cfg["depth"])
    m.load_state_dict(torch.load(f"{run}/model.pt"))
    return m.eval(), norm


def cfm_candidates(model, norm, C, w, steps, seed):
    g = torch.Generator().manual_seed(seed)
    c = data.to_tensor(norm.c(C)).repeat_interleave(K, dim=0)
    t0 = time.time()
    z = sample(model, c, steps=steps, w=w, method="euler", generator=g)
    dt = time.time() - t0
    return norm.x_inv(z.numpy()).reshape(len(C), K, -1), dt


def regression_candidates(model, norm, C):
    t0 = time.time()
    with torch.no_grad():
        z = model(data.to_tensor(norm.c(C))).numpy()
    return norm.x_inv(z)[:, None, :], time.time() - t0


def retrieval_candidates(norm, Xtr, Ctr, C):
    t0 = time.time()
    a, b = norm.c(C), norm.c(Ctr)
    d = ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    idx = np.argsort(d, axis=1)[:, :K]
    return Xtr[idx], time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    d = data.load()
    Xtr, Ctr, Ptr = data.split_arrays(d, "train")
    rng = np.random.default_rng(0)

    def pick(name, n):
        m = np.flatnonzero(d["split"] == name)
        idx = m if n is None or len(m) <= n else rng.choice(m, n, replace=False)
        return np.sort(idx)

    target_sets = {"val": pick("val", N_TARGETS), "test": pick("test", N_TARGETS),
                   "withheld": pick("test_withheld", None)}

    # --- target descriptors: data density and multiplicity (how many distinct
    # training parents already meet the target within tolerance) ---
    norm0 = data.Normalizer(Xtr, Ctr)
    desc = {}
    for name, idx in target_sets.items():
        C = data.raw_condition(d["CL"][idx], d["CD"][idx])
        dist = np.sqrt(((norm0.c(C)[:, None] - norm0.c(Ctr)[None]) ** 2).sum(-1))
        density = (dist < 0.25).sum(1)
        CLtr, CDtr = Ctr[:, 0], np.exp(Ctr[:, 1])
        hit = (np.abs(CLtr[None] - d["CL"][idx][:, None]) <= metrics.CL_TOL) & \
              (np.abs(CDtr[None] - d["CD"][idx][:, None]) / d["CD"][idx][:, None] <= metrics.CD_RTOL)
        multiplicity = np.array([len(np.unique(Ptr[h])) for h in hit])
        desc[name] = dict(idx=idx, C=C, CL=d["CL"][idx], CD=d["CD"][idx],
                          density=density, multiplicity=multiplicity)
    np.savez(f"{OUT}/targets.npz", **{f"{n}_{k}": v for n, dd in desc.items() for k, v in dd.items()})

    rows, region_rows, keep = [], [], {}

    def record(method, seed, w, steps, tset, X, gen_time):
        r = metrics.evaluate_candidates(X, desc[tset]["CL"], desc[tset]["CD"])
        s = metrics.summarize(X, r)
        rows.append(dict(method=method, seed=seed, w=w, steps=steps, targets=tset,
                         gen_time_ms_per_target=1e3 * gen_time / len(X), **s))
        return r

    # --- retrieval baseline (deterministic) ---
    for tset in ["val", "test", "withheld"]:
        X, dt = retrieval_candidates(norm0, Xtr, Ctr, desc[tset]["C"])
        r = record("retrieval", -1, np.nan, np.nan, tset, X, dt)
        for seed in args.seeds:                     # deterministic: same for every seed
            keep[("retrieval", tset, seed)] = (X, r)

    for seed in args.seeds:
        reg, rnorm = load_model(f"results/regression_seed{seed}")
        for tset in ["val", "test", "withheld"]:
            X, dt = regression_candidates(reg, rnorm, desc[tset]["C"])
            r = record("regression", seed, np.nan, np.nan, tset, X, dt)
            keep[("regression", tset, seed)] = (X, r)

        cfm, cnorm = load_model(f"results/cfm_seed{seed}")
        for w in W_GRID:
            for tset in ["val", "test", "withheld"]:
                X, dt = cfm_candidates(cfm, cnorm, desc[tset]["C"], w, DEFAULT_STEPS, seed)
                r = record("cfm", seed, w, DEFAULT_STEPS, tset, X, dt)
                keep[(f"cfm_w{w}", tset, seed)] = (X, r)
        print(f"seed {seed}: w sweep done", flush=True)

    df = pd.DataFrame(rows)
    # choose w* on VALIDATION per-sample success, averaged over seeds
    val = df[(df.method == "cfm") & (df.targets == "val")].groupby("w").success_per_sample.mean()
    w_star = float(val.idxmax())
    print("validation success by w:\n", val.round(3).to_string(), "\nw* =", w_star, flush=True)

    for seed in args.seeds:
        cfm, cnorm = load_model(f"results/cfm_seed{seed}")
        for steps in STEP_GRID:
            if steps == DEFAULT_STEPS and w_star in W_GRID:
                continue                     # already evaluated in the w sweep
            for tset in ["val", "test", "withheld"]:
                X, dt = cfm_candidates(cfm, cnorm, desc[tset]["C"], w_star, steps, seed)
                record("cfm", seed, w_star, steps, tset, X, dt)
    df = pd.DataFrame(rows)
    # choose the number of steps on VALIDATION per-sample success, at w*
    vs = df[(df.method == "cfm") & (df.targets == "val") & (df.w == w_star)].groupby("steps").success_per_sample.mean()
    steps_star = int(vs.idxmax())
    print("validation success by steps:\n", vs.round(3).to_string(), "\nsteps* =", steps_star, flush=True)
    df["w_star"] = w_star
    df["steps_star"] = steps_star
    df.to_csv(f"{OUT}/summary.csv", index=False)

    # --- region breakdown on typical test targets, every seed ---
    # dense/sparse = above/below the median number of training conditions
    # within radius 0.25 of the target (normalized condition space)
    dens = desc["test"]["density"]
    sparse = dens <= np.median(dens)
    for name in dict.fromkeys(["retrieval", "regression", f"cfm_w{w_star}", "cfm_w0.0", "cfm_w2.0"]):
        for seed in args.seeds:
            for tset, mask in [("test_dense", ~sparse), ("test_sparse", sparse), ("withheld", None)]:
                X, r = keep[(name, "withheld" if tset == "withheld" else "test", seed)]
                if mask is not None:
                    X = X[mask]; r = {k: v[mask] for k, v in r.items()}
                region_rows.append(dict(method=name, seed=seed, region=tset, n_targets=len(X),
                                        **metrics.summarize(X, r)))
    pd.DataFrame(region_rows).to_csv(f"{OUT}/regions.csv", index=False)

    s0 = args.seeds[0]
    np.savez_compressed(
        f"{OUT}/candidates_seed0.npz",
        **{f"{m}__{t}__X": v[0] for (m, t, sd), v in keep.items() if sd == s0},
        **{f"{m}__{t}__success": v[1]["success"] for (m, t, sd), v in keep.items() if sd == s0},
        **{f"{m}__{t}__category": metrics.failure_category(v[1]) for (m, t, sd), v in keep.items() if sd == s0},
    )
    print("saved", OUT)


if __name__ == "__main__":
    main()
