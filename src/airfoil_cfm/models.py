"""Networks: the CFM velocity field and the MSE regression baseline.

Both use the same MLP trunk (depth x width, SiLU) so the comparison is fair.
"""
import math

import torch
import torch.nn as nn


def mlp(d_in, d_out, width=256, depth=4):
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


class TimeEmbedding(nn.Module):
    """Sinusoidal features of t in [0, 1], as in transformer position encodings."""

    def __init__(self, dim=32, max_freq=100.0):
        super().__init__()
        freqs = torch.exp(torch.linspace(0, math.log(max_freq), dim // 2))
        self.register_buffer("freqs", freqs)

    def forward(self, t):
        a = t[:, None] * self.freqs[None] * 2 * math.pi
        return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class VelocityField(nn.Module):
    """v_theta(x_t, t, c).

    c is embedded by a linear layer. A learned `null` vector replaces the
    embedding when the condition is dropped, so the same network also learns
    the unconditional velocity v_theta(x_t, t, 0) used by classifier-free guidance.
    """

    def __init__(self, d_x, d_c, width=256, depth=4, d_t=32, d_cemb=64):
        super().__init__()
        self.t_emb = TimeEmbedding(d_t)
        self.c_emb = nn.Linear(d_c, d_cemb)
        self.null = nn.Parameter(torch.zeros(d_cemb))
        self.net = mlp(d_x + d_t + d_cemb, d_x, width, depth)

    def forward(self, x, t, c, drop=None):
        """drop: bool tensor (N,), True where the condition is replaced by `null`."""
        e = self.c_emb(c)
        if drop is not None:
            e = torch.where(drop[:, None], self.null.expand_as(e), e)
        return self.net(torch.cat([x, self.t_emb(t), e], dim=1))


class Regressor(nn.Module):
    """Deterministic baseline c -> x, trained with MSE (learns E[x | c])."""

    def __init__(self, d_x, d_c, width=256, depth=4):
        super().__init__()
        self.net = mlp(d_c, d_x, width, depth)

    def forward(self, c):
        return self.net(c)
