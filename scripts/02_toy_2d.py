"""Sanity check of the CFM code on a 2D toy with a known answer.

Condition c ~ U(-1, 1). Given c, x has two modes:
    x ~ 0.5 N((2c, +1.5), 0.15^2 I) + 0.5 N((2c, -1.5), 0.15^2 I)
A correct CFM model should put about half its samples near each mode;
MSE regression should predict the mean (2c, 0), which is near neither.
Same networks, loss and sampler as the airfoil experiments.
"""
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from airfoil_cfm.cfm import cfm_loss, sample
from airfoil_cfm.models import Regressor, VelocityField

torch.manual_seed(0)
S, SEP = 0.15, 1.5


def draw(n):
    c = torch.rand(n, 1) * 2 - 1
    sign = torch.where(torch.rand(n) < 0.5, 1.0, -1.0)
    x = torch.stack([2 * c[:, 0], SEP * sign], 1) + S * torch.randn(n, 2)
    return x, c


def train(model, loss_fn, steps=4000):
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        x, c = draw(512)
        loss = loss_fn(model, x, c)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return model


v = train(VelocityField(2, 1, width=128, depth=3), lambda m, x, c: cfm_loss(m, x, c))
r = train(Regressor(2, 1, width=128, depth=3), lambda m, x, c: ((m(c) - x) ** 2).sum(1).mean())

c_test = torch.tensor([[-0.5], [0.0], [0.5]])
n = 500
results = {}
fig, axes = plt.subplots(1, 3, figsize=(7, 2.3), sharey=True)
for ax, c in zip(axes, c_test):
    cc = c.repeat(n, 1)
    xs = sample(v, cc, steps=32).numpy()
    xr = r(c[None]).detach().numpy()[0]
    xt, _ = draw(n); xt = xt.numpy(); xt[:, 0] = 2 * c.item() + S * np.random.randn(n)
    d_up = np.linalg.norm(xs - [2 * c.item(), SEP], axis=1)
    d_dn = np.linalg.norm(xs - [2 * c.item(), -SEP], axis=1)
    near = np.minimum(d_up, d_dn) < 3 * S
    results[f"c={c.item():+.1f}"] = {
        "cfm_frac_near_a_mode": float(near.mean()),
        "cfm_frac_upper_mode": float((near & (d_up < d_dn)).sum() / max(near.sum(), 1)),
        "regression_prediction": [float(xr[0]), float(xr[1])],
        "regression_dist_to_nearest_mode": float(min(np.linalg.norm(xr - [2 * c.item(), SEP]),
                                                     np.linalg.norm(xr - [2 * c.item(), -SEP]))),
    }
    ax.scatter(xt[:, 0], xt[:, 1], s=2, color="#BBBBBB", label="true samples")
    ax.scatter(xs[:, 0], xs[:, 1], s=2, color="#4C72B0", label="CFM samples")
    ax.scatter(*xr, marker="X", s=60, color="#C44E52", label="MSE regression")
    ax.set_title(f"c = {c.item():+.1f}", fontsize=9); ax.set_xlim(-2, 2)
axes[0].legend(fontsize=6, frameon=False, loc="center left")
fig.tight_layout()
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)
fig.savefig("figures/toy_2d.png", dpi=200)
os.makedirs("report/figures", exist_ok=True)
fig.savefig("report/figures/toy_2d.pdf", dpi=200)
json.dump(results, open("results/toy_2d.json", "w"), indent=2)
print(json.dumps(results, indent=2))
