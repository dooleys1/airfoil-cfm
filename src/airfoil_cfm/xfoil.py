"""Batch XFOIL evaluation of CST designs (used only to check NeuralFoil).

Each design is written as a coordinate file and analysed by XFOIL in a fresh
process: graphics off, repanelled, viscous at Re = 1e6, M = 0, Ncrit = 9 (the
same condition NeuralFoil is queried at). XFOIL first tries alpha = 4 deg
directly; if that fails, it resets the boundary layer (INIT) and approaches
4 deg in 0.5 deg steps, since a failed point corrupts the state for the next.
The alpha = 4 row of the polar is the result; no such row means XFOIL did not
converge.
"""
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import aero, geometry

XFOIL_BIN = os.environ.get(
    "XFOIL_BIN",
    os.path.join(os.path.dirname(__file__), "..", "..", "third_party", "Xfoil", "bin", "xfoil"),
)


def _coordinates(x_design, n=120):
    """Selig-format coordinates: upper TE -> LE -> lower TE."""
    x = geometry.cosine_grid(n)
    y_u, y_l = geometry.surfaces(x_design, x)
    xs = np.concatenate([x[::-1], x[1:]])
    ys = np.concatenate([y_u[0][::-1], y_l[0][1:]])
    return np.stack([xs, ys], 1)


def run_one(x_design, alpha=aero.ALPHA_DEG, re=aero.REYNOLDS, timeout=30):
    """Return (CL, CD, converged) for one 18-vector design."""
    with tempfile.TemporaryDirectory() as tmp:
        # XFOIL truncates long file names, so use short names relative to cwd=tmp
        af, polar = "af.dat", "polar.txt"
        with open(os.path.join(tmp, af), "w") as f:
            f.write("design\n")
            np.savetxt(f, _coordinates(x_design), fmt="%.8f")
        commands = "\n".join([
            "PLOP", "G F", "",                 # graphics off
            f"LOAD {af}",
            "PANE",                            # repanel to XFOIL's default 160 panels
            "OPER", f"VISC {re:.0f}", "ITER 200",
            "PACC", polar, "",                 # accumulate converged points to polar file
            f"ALFA {alpha}",
            "INIT",                            # fallback: reset BL, then step up to alpha
            f"ASEQ 0.5 {alpha} 0.5",
            "", "QUIT", "",
        ])
        try:
            subprocess.run([os.path.abspath(XFOIL_BIN)], input=commands, text=True,
                           capture_output=True, timeout=timeout, cwd=tmp)
        except subprocess.TimeoutExpired:
            return np.nan, np.nan, False
        if not os.path.exists(os.path.join(tmp, polar)):
            return np.nan, np.nan, False
        rows = []
        for line in open(os.path.join(tmp, polar)):
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                rows.append([float(v) for v in parts[:3]])   # alpha, CL, CD
            except ValueError:
                continue                                      # header lines
        for a, cl, cd in rows:
            if abs(a - alpha) < 1e-6:
                return cl, cd, True
        return np.nan, np.nan, False


def evaluate(X, workers=10):
    """CL, CD, converged for a batch of designs, run in parallel processes."""
    X = np.atleast_2d(X)
    with ThreadPoolExecutor(workers) as pool:
        res = list(pool.map(run_one, X))
    res = np.array(res, dtype=float)
    return {"CL": res[:, 0], "CD": res[:, 1], "converged": res[:, 2].astype(bool)}
