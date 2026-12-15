"""Build the airfoil dataset and run the go/no-go checks.

1. Fit 8-weight-per-side CST to every airfoil in the UIUC database copy that
   ships with AeroSandbox ("parents").
2. Keep parents with a good CST fit, a plausible thickness, and a confident
   NeuralFoil analysis.
3. Make perturbed copies of each parent (Gaussian noise on the CST vector).
4. Label everything with NeuralFoil at alpha = 4 deg, Re = 1e6.
5. Split by parent airfoil (70/15/15), so copies of one shape never cross splits,
   and carve out a withheld block of (CL, CD) space for the extrapolation test.

Output: data/dataset.npz and data/go_no_go.json, plus figures/data_coverage.png.
"""
import json
import os
import warnings

import aerosandbox as asb
import matplotlib.pyplot as plt
import numpy as np

from airfoil_cfm import aero, geometry

SEED = 0
N_COPIES = 10          # perturbed copies per parent
NOISE_SCALE = 0.10     # perturbation std, as a fraction of each parameter's spread across parents
FIT_RMS_MAX = 1e-3     # max RMS surface error of the CST fit (fraction of chord)
TMAX_RANGE = (0.04, 0.25)
SPLIT = (0.70, 0.15, 0.15)

os.makedirs("data", exist_ok=True)
os.makedirs("figures", exist_ok=True)
rng = np.random.default_rng(SEED)
warnings.filterwarnings("ignore")

# ---------- 1. fit CST to the UIUC airfoils ----------
db = os.path.join(os.path.dirname(asb.__file__), "geometry", "airfoil", "airfoil_database")
files = sorted(f for f in os.listdir(db) if f.endswith(".dat"))
xg = geometry.cosine_grid(100)[1:-1]
names, params, fit_rms = [], [], []
n_load_fail = 0
for f in files:
    try:
        af = asb.Airfoil(name=f[:-4], coordinates=os.path.join(db, f)).normalize()
        kaf = af.to_kulfan_airfoil(n_weights_per_side=geometry.N_WEIGHTS)
        p = geometry.from_kulfan_airfoil(kaf)
        y_u, y_l = geometry.surfaces(p, xg)
        t_cst, c_cst = (y_u - y_l)[0], ((y_u + y_l) / 2)[0]
        err = np.sqrt(np.mean((af.local_thickness(xg) - t_cst) ** 2 + (af.local_camber(xg) - c_cst) ** 2))
        if not np.all(np.isfinite(p)) or not np.isfinite(err):
            raise ValueError("non-finite fit")
    except Exception:
        n_load_fail += 1
        continue
    names.append(f[:-4]); params.append(p); fit_rms.append(err)
names, params, fit_rms = np.array(names), np.array(params), np.array(fit_rms)

# ---------- 2. filter parents ----------
lab = aero.evaluate(params)
keep = (
    (fit_rms < FIT_RMS_MAX)
    & geometry.is_valid(params, tmax_range=TMAX_RANGE)
    & (lab["conf"] >= aero.CONFIDENCE_MIN)
)
P, P_names = params[keep], names[keep]

# ---------- 3. perturb ----------
sigma = NOISE_SCALE * P.std(axis=0)
X = [P]
parent = [np.arange(len(P))]
for _ in range(N_COPIES):
    X.append(P + sigma * rng.standard_normal(P.shape))
    parent.append(np.arange(len(P)))
X, parent = np.concatenate(X), np.concatenate(parent)
X[:, 17] = np.abs(X[:, 17])                      # trailing-edge thickness must be >= 0
is_parent = np.zeros(len(X), bool); is_parent[:len(P)] = True

# ---------- 4. label + validity ----------
lab = aero.evaluate(X)
valid = geometry.is_valid(X, tmax_range=TMAX_RANGE)
ok = valid & (lab["conf"] >= aero.CONFIDENCE_MIN)
n_pert = (~is_parent).sum()
X, parent, is_parent = X[ok], parent[ok], is_parent[ok]
CL, CD, conf = lab["CL"][ok], lab["CD"][ok], lab["conf"][ok]

# ---------- 5. splits ----------
perm = rng.permutation(len(P))
n_tr, n_va = int(SPLIT[0] * len(P)), int(SPLIT[1] * len(P))
split_of_parent = np.empty(len(P), "<U5")
split_of_parent[perm[:n_tr]] = "train"
split_of_parent[perm[n_tr:n_tr + n_va]] = "val"
split_of_parent[perm[n_tr + n_va:]] = "test"
split = split_of_parent[parent]

# Withheld block: the high-lift, low-drag corner (in quantiles of the full data).
# Every sample inside it is removed from train/val; test samples inside it form
# the "withheld" test set.
cl_lo, cl_hi = np.quantile(CL, [0.75, 0.95])
cd_lo, cd_hi = np.quantile(CD, [0.05, 0.40])
in_block = (CL >= cl_lo) & (CL <= cl_hi) & (CD >= cd_lo) & (CD <= cd_hi)
split = np.where(in_block & (split != "test"), "drop", split)
split = np.where(in_block & (split == "test"), "test_withheld", split)

np.savez(
    "data/dataset.npz", X=X, CL=CL, CD=CD, conf=conf, parent=parent,
    parent_names=P_names, is_parent=is_parent, split=split,
    withheld_block=np.array([cl_lo, cl_hi, cd_lo, cd_hi]), sigma=sigma,
)

report = {
    "uiuc_files": len(files),
    "load_or_fit_failures": n_load_fail,
    "fit_rms_median": float(np.median(fit_rms)),
    "fit_rms_p95": float(np.percentile(fit_rms, 95)),
    "parents_kept": int(keep.sum()),
    "parents_dropped_fit": int((fit_rms >= FIT_RMS_MAX).sum()),
    "perturbed_generated": int(n_pert),
    "perturbed_kept_fraction": float(ok[len(P):].mean()),
    "low_confidence_fraction_perturbed": float((lab["conf"][len(P):] < aero.CONFIDENCE_MIN).mean()),
    "invalid_fraction_perturbed": float((~valid[len(P):]).mean()),
    "total_samples": int(len(X)),
    "split_counts": {s: int((split == s).sum()) for s in np.unique(split)},
    "CL_range": [float(CL.min()), float(CL.max())],
    "CD_range": [float(CD.min()), float(CD.max())],
    "withheld_block": {"CL": [float(cl_lo), float(cl_hi)], "CD": [float(cd_lo), float(cd_hi)]},
}
json.dump(report, open("data/go_no_go.json", "w"), indent=2)
print(json.dumps(report, indent=2))

# ---------- coverage figure ----------
fig, ax = plt.subplots(figsize=(4.5, 3.4))
for s, col in [("train", "#4C72B0"), ("val", "#55A868"), ("test", "#8172B2"),
               ("drop", "#BBBBBB"), ("test_withheld", "#C44E52")]:
    m = split == s
    ax.scatter(CD[m] * 1e4, CL[m], s=1.5, alpha=0.5, color=col, label=s, rasterized=True)
ax.add_patch(plt.Rectangle((cd_lo * 1e4, cl_lo), (cd_hi - cd_lo) * 1e4, cl_hi - cl_lo,
                           fill=False, ec="#C44E52", lw=1))
ax.set_xlabel(r"$C_D$ (counts, $\times 10^{-4}$)"); ax.set_ylabel(r"$C_L$")
ax.legend(markerscale=6, fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig("figures/data_coverage.png", dpi=200)
os.makedirs("report/figures", exist_ok=True)
fig.savefig("report/figures/data_coverage.pdf", dpi=200)
