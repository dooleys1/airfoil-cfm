"""Dataset loading and normalization.

Designs x are z-scored per CST parameter. Conditions are c = (CL, log CD),
z-scored; log CD because drag is positive and right-skewed. All statistics
come from the training split only.
"""
import numpy as np
import torch

DATA_PATH = "data/dataset.npz"


def load(path=DATA_PATH):
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}


def raw_condition(CL, CD):
    return np.stack([CL, np.log(CD)], axis=1)


class Normalizer:
    def __init__(self, X_train, C_train):
        self.x_mu, self.x_sd = X_train.mean(0), X_train.std(0)
        self.c_mu, self.c_sd = C_train.mean(0), C_train.std(0)

    def x(self, X):
        return (X - self.x_mu) / self.x_sd

    def x_inv(self, Z):
        return Z * self.x_sd + self.x_mu

    def c(self, C):
        return (C - self.c_mu) / self.c_sd

    def state(self):
        return {k: v.tolist() for k, v in vars(self).items()}

    @classmethod
    def from_state(cls, s):
        obj = cls.__new__(cls)
        for k, v in s.items():
            setattr(obj, k, np.array(v))
        return obj


def split_arrays(d, name):
    m = d["split"] == name
    return d["X"][m], raw_condition(d["CL"][m], d["CD"][m]), d["parent"][m]


def to_tensor(a, device="cpu"):
    return torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)
