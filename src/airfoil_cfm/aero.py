"""Aerodynamic evaluation with NeuralFoil.

NeuralFoil is a neural network trained to reproduce XFOIL. It stands in for
XFOIL in this project (see README: deviation from the proposal). It returns an
`analysis_confidence` in [0, 1], used here in place of XFOIL's convergence flag.
"""
import warnings
import numpy as np
import neuralfoil as nf

from .geometry import to_kulfan_dict

# Fixed operating condition for the whole project
ALPHA_DEG = 4.0
REYNOLDS = 1e6
MODEL_SIZE = "xlarge"
CONFIDENCE_MIN = 0.90   # below this, an analysis counts as "not converged"


def evaluate(X, batch=20000):
    """Return CL, CD, confidence for a batch of designs X (N, 18)."""
    X = np.atleast_2d(np.asarray(X, float))
    out = {"CL": [], "CD": [], "conf": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for i in range(0, len(X), batch):
            r = nf.get_aero_from_kulfan_parameters(
                to_kulfan_dict(X[i:i + batch]), alpha=ALPHA_DEG, Re=REYNOLDS,
                model_size=MODEL_SIZE,
            )
            out["CL"].append(np.asarray(r["CL"]).ravel())
            out["CD"].append(np.asarray(r["CD"]).ravel())
            out["conf"].append(np.asarray(r["analysis_confidence"]).ravel())
    return {k: np.concatenate(v) for k, v in out.items()}
