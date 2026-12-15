"""Train one model (CFM or regression) for one seed.

    python scripts/train.py --config configs/cfm.yaml --seed 0

Saves results/<model>_seed<k>/{model.pt, normalizer.json, config.json, log.csv}.
The checkpoint kept is the one with the lowest validation loss.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import yaml

from airfoil_cfm import data
from airfoil_cfm.cfm import cfm_loss
from airfoil_cfm.models import Regressor, VelocityField


def build(cfg, d_x, d_c):
    if cfg["model"] == "cfm":
        return VelocityField(d_x, d_c, cfg["width"], cfg["depth"])
    return Regressor(d_x, d_c, cfg["width"], cfg["depth"])


def loss_fn(cfg, model, x, c):
    if cfg["model"] == "cfm":
        return cfm_loss(model, x, c, cfg["p_uncond"])
    return ((model(c) - x) ** 2).sum(1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    cfg["seed"] = args.seed
    out = args.out or f"results/{cfg['model']}_seed{args.seed}"
    os.makedirs(out, exist_ok=True)

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    d = data.load()
    Xtr, Ctr, _ = data.split_arrays(d, "train")
    Xva, Cva, _ = data.split_arrays(d, "val")
    norm = data.Normalizer(Xtr, Ctr)
    xtr, ctr = data.to_tensor(norm.x(Xtr)), data.to_tensor(norm.c(Ctr))
    xva, cva = data.to_tensor(norm.x(Xva)), data.to_tensor(norm.c(Cva))

    model = build(cfg, xtr.shape[1], ctr.shape[1])
    opt = torch.optim.Adam(model.parameters(), cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"])

    log, best, t0 = [], np.inf, time.time()
    for step in range(1, cfg["steps"] + 1):
        idx = torch.randint(0, len(xtr), (cfg["batch"],))
        loss = loss_fn(cfg, model, xtr[idx], ctr[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if step % cfg["eval_every"] == 0:
            model.eval()
            # Validation uses fixed noise; save/restore the RNG so the training
            # stream (and hence each seed's run) is unaffected.
            rng_state = torch.get_rng_state()
            torch.manual_seed(12345)
            with torch.no_grad():
                # CFM loss is stochastic (x0, t); average a few passes for a stable number
                reps = 5 if cfg["model"] == "cfm" else 1
                vl = float(np.mean([loss_fn(cfg, model, xva, cva).item() for _ in range(reps)]))
            torch.set_rng_state(rng_state)
            model.train()
            log.append({"step": step, "train_loss": loss.item(), "val_loss": vl,
                        "time_s": time.time() - t0})
            if vl < best:
                best = vl
                torch.save(model.state_dict(), f"{out}/model.pt")
    json.dump(cfg, open(f"{out}/config.json", "w"), indent=2)
    json.dump(norm.state(), open(f"{out}/normalizer.json", "w"))
    with open(f"{out}/log.csv", "w") as f:
        f.write("step,train_loss,val_loss,time_s\n")
        for r in log:
            f.write(f"{r['step']},{r['train_loss']:.5f},{r['val_loss']:.5f},{r['time_s']:.1f}\n")
    print(f"{out}: best val loss {best:.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
