"""Conditional flow matching: training loss and guided ODE sampling.

Linear path   x_t = (1 - t) x0 + t x1,   x0 ~ N(0, I),  x1 ~ data
Target        d/dt x_t = x1 - x0
Loss          E || v_theta(x_t, t, c) - (x1 - x0) ||^2
The minimizer is the marginal velocity E[x1 - x0 | x_t, c], whose flow carries
N(0, I) to p(x | c).
"""
import torch


def cfm_loss(model, x1, c, p_uncond=0.15):
    x0 = torch.randn_like(x1)
    t = torch.rand(x1.shape[0], device=x1.device)
    xt = (1 - t[:, None]) * x0 + t[:, None] * x1
    drop = torch.rand(x1.shape[0], device=x1.device) < p_uncond
    v = model(xt, t, c, drop=drop)
    return ((v - (x1 - x0)) ** 2).sum(dim=1).mean()


def guided_velocity(model, x, t, c, w):
    """v_uncond + w (v_cond - v_uncond).  w=0: unconditional, w=1: plain CFM."""
    tt = torch.full((x.shape[0],), t, device=x.device)
    if w == 1.0:
        return model(x, tt, c)
    if w == 0.0:
        return model(x, tt, c, drop=torch.ones(x.shape[0], dtype=torch.bool, device=x.device))
    # one batched call for both branches
    xx, ttt, cc = torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([c, c])
    drop = torch.cat([torch.zeros(x.shape[0], dtype=torch.bool, device=x.device),
                      torch.ones(x.shape[0], dtype=torch.bool, device=x.device)])
    v_c, v_u = model(xx, ttt, cc, drop=drop).chunk(2)
    return v_u + w * (v_c - v_u)


@torch.no_grad()
def sample(model, c, steps=32, w=1.0, method="midpoint", generator=None):
    """Integrate dx/dt = v from t=0 to 1 with a fixed-step solver.

    c: (N, d_c) normalized conditions (repeat a target to get several samples).
    """
    x = torch.randn(c.shape[0], model.net[-1].out_features, device=c.device, generator=generator)
    h = 1.0 / steps
    for k in range(steps):
        t = k * h
        if method == "euler":
            x = x + h * guided_velocity(model, x, t, c, w)
        elif method == "midpoint":
            x_mid = x + 0.5 * h * guided_velocity(model, x, t, c, w)
            x = x + h * guided_velocity(model, x_mid, t + 0.5 * h, c, w)
        else:
            raise ValueError(method)
    return x
