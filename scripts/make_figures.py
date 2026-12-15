"""Figures and LaTeX tables for the report, from results/eval/*.

    python scripts/make_figures.py
Writes figures/*.pdf|png and report/tables/*.tex (numbers are never typed by hand).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from airfoil_cfm import geometry

os.makedirs("figures", exist_ok=True)
os.makedirs("report/tables", exist_ok=True)
os.makedirs("report/figures", exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
BLUE, RED, GRAY, GREEN, PURPLE = "#4C72B0", "#C44E52", "#7F7F7F", "#55A868", "#8172B2"

df = pd.read_csv("results/eval/summary.csv")
reg = pd.read_csv("results/eval/regions.csv")
w_star = df.w_star.iloc[0]
main = df[(df.steps.isna()) | (df.steps == 32)]


def ms(frame, col):
    return frame[col].mean(), frame[col].std()


def save(fig, name):
    fig.savefig(f"figures/{name}.pdf"); fig.savefig(f"figures/{name}.png", dpi=200)
    fig.savefig(f"report/figures/{name}.pdf")          # the report folder is self-contained
    plt.close(fig)


# ---------- Figure: guidance sweep ----------
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1))
for tset, col, mk in [("test", BLUE, "o"), ("withheld", RED, "s")]:
    g = main[(main.method == "cfm") & (main.targets == tset)].groupby("w")
    for ax, metric in zip(axes, ["success_per_sample", "valid_rate", "diversity_success"]):
        m, s = g[metric].mean(), g[metric].std()
        ax.errorbar(m.index, m.values, yerr=s.values, color=col, marker=mk, ms=3, lw=1,
                    capsize=2, label=f"CFM ({tset})")
for ax, metric, title in zip(axes, ["success_per_sample", "valid_rate", "diversity_success"],
                             ["per-sample success", "valid geometry rate", "diversity (successes)"]):
    for meth, col, ls in [("regression", GRAY, "--"), ("retrieval", GREEN, ":")]:
        f = main[(main.method == meth) & (main.targets == "test")]
        if f[metric].notna().any() and not (meth == "regression" and metric == "diversity_success"):
            ax.axhline(f[metric].mean(), color=col, ls=ls, lw=1, label=f"{meth} (test)")
    ax.set_xlabel("guidance weight $w$"); ax.set_title(title, fontsize=8)
axes[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); save(fig, "guidance_sweep")

# ---------- Figure: ODE steps ----------
st = df[(df.method == "cfm") & (df.targets == "test") & (df.w == w_star)].groupby("steps")
fig, ax = plt.subplots(1, 2, figsize=(5.4, 2.1))
for a, metric, title in zip(ax, ["success_per_sample", "diversity_success"],
                            ["per-sample success", "diversity (successes)"]):
    m, s = st[metric].mean(), st[metric].std()
    a.errorbar(m.index, m.values, yerr=s.values, color=BLUE, marker="o", ms=3, lw=1, capsize=2,
               label=f"CFM ($w={w_star:g}$)")
    f = main[(main.method == "regression") & (main.targets == "test")]
    if metric == "success_per_sample":
        a.axhline(f[metric].mean(), color=GRAY, ls="--", lw=1, label="regression")
        r = main[(main.method == "retrieval") & (main.targets == "test")]
        a.axhline(r[metric].mean(), color=GREEN, ls=":", lw=1, label="retrieval")
    a.set_xscale("log", base=2); a.set_xlabel("Euler steps"); a.set_title(title, fontsize=8)
ax[0].legend(fontsize=6, frameon=False)
fig.tight_layout(); save(fig, "steps_sweep")

# ---------- Figure: failure categories by region ----------
cats = ["success", "miss_CL", "miss_CD", "miss_both", "low_confidence", "invalid"]
colors = [GREEN, "#DD8452", "#E4C04A", RED, PURPLE, "#333333"]
names = {"retrieval": "retrieval", "regression": "regression", f"cfm_w{w_star}": f"CFM w={w_star:g}",
         "cfm_w2.0": "CFM w=2"}
regions = ["test_dense", "test_sparse", "withheld"]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
for ax, rg in zip(axes, regions):
    sub = reg[reg.region == rg].groupby("method")[[f"cat_{c}" for c in cats]].mean()
    sub = sub.loc[[m for m in names if m in sub.index]]
    bottom = np.zeros(len(sub))
    for c, col in zip(cats, colors):
        ax.bar(range(len(sub)), sub[f"cat_{c}"], bottom=bottom, color=col, label=c.replace("_", " "))
        bottom += sub[f"cat_{c}"].values
    ax.set_xticks(range(len(sub))); ax.set_xticklabels([names[m] for m in sub.index], rotation=25, ha="right")
    ax.set_title(rg.replace("_", " "), fontsize=8)
axes[0].set_ylabel("fraction of candidates")
axes[-1].legend(fontsize=6, frameon=False, bbox_to_anchor=(1.0, 1.0), loc="upper left")
fig.tight_layout(); save(fig, "failure_categories")

# ---------- Figure: design gallery (seed 0) ----------
cand = np.load("results/eval/candidates_seed0.npz")
tg = np.load("results/eval/targets.npz")
key = f"cfm_w{w_star}"
Xc, Sc = cand[f"{key}__test__X"], cand[f"{key}__test__success"]
Xr, Sr = cand["regression__test__X"], cand["regression__test__success"]
dens = tg["test_density"]
# targets where regression fails and CFM succeeds many times, spread over the sparse region
order = np.argsort(-Sc.sum(1) + 100 * Sr[:, 0])
picks = [i for i in order if not Sr[i, 0] and dens[i] <= np.median(dens)][:3]
x = geometry.cosine_grid(120)
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.45))
for ax, i in zip(axes, picks):
    succ = np.flatnonzero(Sc[i])
    # show up to 6 mutually distinct successful designs (greedy farthest-point)
    shapes = geometry.shape_vector(Xc[i, succ])
    chosen = [0]
    while len(chosen) < min(6, len(succ)):
        dmin = np.min([np.linalg.norm(shapes - shapes[j], axis=1) for j in chosen], axis=0)
        chosen.append(int(np.argmax(dmin)))
    for j, k in enumerate(chosen):
        yu, yl = geometry.surfaces(Xc[i, succ[k]], x)
        ax.plot(np.r_[x, x[::-1]], np.r_[yu[0], yl[0][::-1]], color=BLUE, lw=0.7, alpha=0.8,
                label="CFM successes" if j == 0 else None)
    yu, yl = geometry.surfaces(Xr[i, 0], x)
    ax.plot(np.r_[x, x[::-1]], np.r_[yu[0], yl[0][::-1]], color=RED, lw=1.1, ls="--", label="regression (fails)")
    ax.set_aspect(2.0); ax.set_ylim(-0.09, 0.13); ax.axis("off")   # vertical scale x2
    ax.set_title(rf"$C_L^*={tg['test_CL'][i]:.2f}$, $C_D^*={tg['test_CD'][i] * 1e4:.0f}$ cts; "
                 f"{len(succ)}/32 succeed", fontsize=7)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, fontsize=7, frameon=False, loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.1, 1, 1)); save(fig, "design_gallery")

# ---------- LaTeX tables ----------
def fmt(m, s, pct=True, nd=1):
    if np.isnan(m):
        return "--"
    if pct:
        return f"{100 * m:.{nd}f}" + ("" if np.isnan(s) or abs(s) < 1e-9 else rf" $\pm$ {100 * s:.{nd}f}")
    return f"{m:.3f}" + ("" if np.isnan(s) or abs(s) < 1e-9 else rf" $\pm$ {s:.3f}")


steps_star = int(df.steps_star.iloc[0])
rows = [("Retrieval ($k{=}32$)", "retrieval", None), ("MSE regression", "regression", None)] + \
       [(rf"CFM, $w={w:g}$" + (r" ($w^\star$)" if w == w_star else ""), "cfm", w) for w in [0.0, 0.5, 1.0, 2.0, 4.0]] + \
       [(rf"CFM, $w^\star$, {steps_star} steps ($s^\star$)", "cfm_steps_star", w_star)]
cols = [("success_per_sample", True), ("success_best_of_K", True), ("valid_rate", True),
        ("CL_MAE", False), ("CD_relMAE", True), ("diversity_success", False)]
lines = []
for tset in ["test", "withheld"]:
    lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{'Typical test targets (200)' if tset == 'test' else 'Withheld block (80)'}}}}}\\")
    for label, meth, w in rows:
        if meth == "cfm_steps_star":
            f = df[(df.method == "cfm") & (df.targets == tset) & (df.w == w) & (df.steps == steps_star)]
        else:
            f = main[(main.method == meth) & (main.targets == tset)]
            if w is not None:
                f = f[f.w == w]
        cells = []
        for c, pct in cols:
            m, s = ms(f, c)
            if meth == "regression" and c == "diversity_success":
                cells.append("0 (one design)")
            else:
                cells.append(fmt(m, s, pct))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
lines = lines[:-1]
open("report/tables/main_results.tex", "w").write("\n".join(lines) + "\n")

lines = []
for rg, label in [("test_dense", "Dense"), ("test_sparse", "Sparse"), ("withheld", "Withheld")]:
    cells = []
    for meth in ["retrieval", "regression", f"cfm_w{w_star}"]:
        f = reg[(reg.region == rg) & (reg.method == meth)]
        cells.append(fmt(*ms(f, "success_per_sample")))
        cells.append(fmt(*ms(f, "success_best_of_K")))
    lines.append(label + " & " + " & ".join(cells) + r" \\")
open("report/tables/regions.tex", "w").write("\n".join(lines) + "\n")

# key numbers for the text
st_m = st["success_per_sample"].mean()
mult = tg["test_multiplicity"]
summary = {
    "w_star": w_star,
    "steps1_success": st_m.loc[1], "steps2_success": st_m.loc[2], "steps4_success": st_m.loc[4],
    "steps64_success": st_m.loc[64],
    "multiplicity_median": float(np.median(mult)), "multiplicity_frac_ge2": float((mult >= 2).mean()),
    "withheld_multiplicity_median": float(np.median(tg["withheld_multiplicity"])),
}
pd.Series(summary).to_csv("results/eval/key_numbers.csv")
print(pd.Series(summary).round(3).to_string())
print("gallery targets:", picks)
