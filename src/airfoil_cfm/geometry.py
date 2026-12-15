"""CST (Kulfan) airfoil geometry.

A design x is an 18-vector:
    x[0:8]   upper-surface Bernstein weights
    x[8:16]  lower-surface Bernstein weights
    x[16]    leading-edge modification weight
    x[17]    trailing-edge thickness
This is exactly the parameterization NeuralFoil takes as input, and the
surface formula below mirrors aerosandbox.get_kulfan_coordinates (N1=0.5, N2=1),
vectorized over a batch of designs.
"""
import numpy as np
from math import comb

N_WEIGHTS = 8
N_PARAMS = 2 * N_WEIGHTS + 2
PARAM_NAMES = (
    [f"upper_{i}" for i in range(N_WEIGHTS)]
    + [f"lower_{i}" for i in range(N_WEIGHTS)]
    + ["leading_edge_weight", "TE_thickness"]
)


def cosine_grid(n=100):
    """Chordwise points clustered at the leading and trailing edges."""
    return 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))


def to_kulfan_dict(X):
    """(N, 18) array -> NeuralFoil's kulfan_parameters dict (weights shaped (8, N))."""
    X = np.atleast_2d(X)
    return {
        "upper_weights": X[:, :N_WEIGHTS].T,
        "lower_weights": X[:, N_WEIGHTS:2 * N_WEIGHTS].T,
        "leading_edge_weight": X[:, 16],
        "TE_thickness": X[:, 17],
    }


def from_kulfan_airfoil(kaf):
    """aerosandbox.KulfanAirfoil -> 18-vector."""
    return np.concatenate([
        np.asarray(kaf.upper_weights, float),
        np.asarray(kaf.lower_weights, float),
        [float(kaf.leading_edge_weight), float(kaf.TE_thickness)],
    ])


def surfaces(X, x=None):
    """Upper and lower surface heights y_u, y_l, each (N, len(x))."""
    X = np.atleast_2d(X)
    x = cosine_grid() if x is None else x
    n = N_WEIGHTS - 1
    C = np.sqrt(x) * (1 - x)                                         # class function
    B = np.stack([comb(n, i) * x**i * (1 - x)**(n - i) for i in range(n + 1)])  # (8, P)
    y_u = (X[:, :N_WEIGHTS] @ B) * C
    y_l = (X[:, N_WEIGHTS:2 * N_WEIGHTS] @ B) * C
    te = X[:, 17:18] * x / 2
    lem = X[:, 16:17] * x * (1 - x) ** (N_WEIGHTS + 0.5)
    return y_u + te + lem, y_l - te + lem


def thickness(X, x=None):
    y_u, y_l = surfaces(X, x)
    return y_u - y_l


def shape_vector(X, n=100):
    """Concatenated surface heights; the space where diversity is measured."""
    y_u, y_l = surfaces(X, cosine_grid(n))
    return np.concatenate([y_u, y_l], axis=1)


def is_valid(X, t_min=0.0, tmax_range=(0.0, np.inf)):
    """Valid = upper surface above lower surface on the whole interior of the chord,
    non-negative trailing-edge thickness, and maximum thickness inside tmax_range."""
    x = cosine_grid(200)[1:-1]                         # exclude the two endpoints
    t = thickness(X, x)
    tmax = t.max(axis=1)
    return (
        (t.min(axis=1) > t_min)
        & (np.atleast_2d(X)[:, 17] >= 0)
        & (tmax >= tmax_range[0])
        & (tmax <= tmax_range[1])
    )
