"""Quick checks: run with `pytest -q`."""
import aerosandbox as asb
import numpy as np
import torch

from airfoil_cfm import geometry
from airfoil_cfm.cfm import cfm_loss, sample
from airfoil_cfm.models import VelocityField


def test_cst_surfaces_match_aerosandbox():
    kaf = asb.Airfoil("naca2412").to_kulfan_airfoil(n_weights_per_side=8)
    p = geometry.from_kulfan_airfoil(kaf)
    from aerosandbox.geometry.airfoil.airfoil_families import get_kulfan_coordinates
    coords = get_kulfan_coordinates(
        lower_weights=kaf.lower_weights, upper_weights=kaf.upper_weights,
        leading_edge_weight=kaf.leading_edge_weight, TE_thickness=kaf.TE_thickness,
        n_points_per_side=100)
    x_up = coords[:100][::-1, 0]
    y_up = coords[:100][::-1, 1]
    y_u, _ = geometry.surfaces(p, x_up)
    assert np.allclose(y_u[0], y_up, atol=1e-10)


def test_validity_rejects_crossed_surfaces():
    kaf = asb.Airfoil("naca0012").to_kulfan_airfoil(n_weights_per_side=8)
    p = geometry.from_kulfan_airfoil(kaf)
    bad = p.copy()
    bad[:8], bad[8:16] = p[8:16], p[:8]          # swap upper and lower
    assert geometry.is_valid(p[None])[0] and not geometry.is_valid(bad[None])[0]


def test_one_euler_step_lands_on_model_mean():
    """With one Euler step from t=0, x1 = x0 + v(x0, 0, c). At the optimum
    v(x0, 0, c) = E[x1 | c] - x0, so the sample is E[x1 | c] for every x0."""
    torch.manual_seed(0)
    mean = torch.tensor([2.0, -1.0])
    m = VelocityField(2, 1, width=64, depth=2)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(1500):
        x1 = mean + 0.3 * torch.randn(256, 2)
        loss = cfm_loss(m, x1, torch.zeros(256, 1), p_uncond=0.0)
        opt.zero_grad(); loss.backward(); opt.step()
    xs = sample(m, torch.zeros(500, 1), steps=1, method="euler")
    assert torch.allclose(xs.mean(0), mean, atol=0.1)
    assert xs.std(0).max() < 0.15        # collapsed near the mean, unlike the data (std 0.3)


def test_xfoil_matches_builtin_reference_if_built():
    """CST NACA 2412 at alpha=4, Re=1e6 in our XFOIL build vs. NeuralFoil."""
    import os
    import pytest
    from airfoil_cfm import aero, xfoil
    if not os.path.exists(xfoil.XFOIL_BIN):
        pytest.skip("XFOIL not built (scripts/install_xfoil.sh)")
    p = geometry.from_kulfan_airfoil(asb.Airfoil("naca2412").to_kulfan_airfoil(8))
    cl, cd, ok = xfoil.run_one(p)
    nf = aero.evaluate(p[None])
    assert ok and abs(cl - nf["CL"][0]) < 0.03 and abs(cd - nf["CD"][0]) / cd < 0.05
