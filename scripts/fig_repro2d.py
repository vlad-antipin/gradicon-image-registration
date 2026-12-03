"""Report figure: the 2D reproduction in one row. (a) Fig. 3, lambda sweep on Triangles and Circles; (b, c) Fig. 4.

    uv run scripts/fig_repro2d.py      -> results/figs/repro-2d.{pdf,png}

(a) runs triangles-<reg>-e<exp>-ep10-s0 from `train2d.py --reg ... --exp -4 -2 0 2 4 --epochs 10`, each point the mean
of the last 100 steps (training set, as in the paper). (b, c) the four Fig. 4 runs, 40-step running mean.
"""

import numpy as np
import matplotlib.pyplot as plt

from gradicon.experiments import FIG4_EPOCHS, FIG4_EXPONENTS, all_runs, load_run, run_name
from gradicon.models import RESULTS_DIR

plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "legend.fontsize": 6})
COLORS = {"bending": "tab:blue", "diffusion": "tab:olive", "icon": "tab:green", "gradicon": "tab:red", "svf": "tab:purple"}
LABELS = {"bending": "bending", "diffusion": "diffusion", "icon": "ICON", "gradicon": "GradICON", "svf": "SVF + diffusion"}
FLOOR = 1e-5  # %|J| = 0 drawn at the axis floor


def running_mean(x, k=40):
    return np.array([x[max(j - k, 0): j + 1].mean() for j in range(len(x))])


fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.1))
ax = axes[0]
for reg, color in COLORS.items():
    runs = sorted(all_runs(f"triangles-{reg}-e*-ep10-s0"), key=lambda r: r["config"]["exponent"])
    if not runs:
        continue
    x = [r["summary"]["similarity"] for r in runs]
    y = [max(r["summary"]["folds_percent"], FLOOR) for r in runs]
    ax.plot(x, y, "o-", ms=2.5, lw=0.9, color=color, label=LABELS[reg])
    i0 = [r["config"]["exponent"] for r in runs].index(0) if 0 in [r["config"]["exponent"] for r in runs] else None
    if i0 is not None:
        ax.plot(x[i0], y[i0], "o", ms=6, mfc="none", mec="k", mew=0.6)
ax.set(xlabel="dissimilarity (1 - LNCC)", ylabel=r"$\%|J|$", yscale="log", title=r"(a) $\lambda$ sweep, Triangles")
ax.legend(frameon=False)

styles = {"gradicon": ("tab:red", "GradICON"), "icon": ("tab:green", "ICON")}
for (dataset, reg), exponent in FIG4_EXPONENTS.items():
    try:
        r = load_run(run_name(dataset, reg, exponent, FIG4_EPOCHS[dataset], 0))
    except FileNotFoundError:
        continue
    h, f = r["history"], r["fields"]
    pixels = np.prod(r["config"]["input_shape"][2:])
    color, label = styles[reg]
    ls = "-" if dataset == "drive" else "--"
    name = "DRIVE" if dataset == "drive" else "Triangles"
    axes[1].plot(running_mean(h[:, f.index("similarity_loss")] / 2), ls, lw=0.9, color=color, label=f"{label}, {name}")
    axes[2].plot(np.maximum(running_mean(h[:, -1] / pixels * 100), FLOOR), ls, lw=0.9, color=color)
axes[1].set(xlabel="iteration", ylabel="dissimilarity (1 - LNCC)", title="(b) convergence")
axes[2].set(xlabel="iteration", ylabel=r"$\%|J|$", yscale="log", title=r"(c) $\%|J|$ during training")
axes[1].legend(frameon=False, loc="upper right")
fig.tight_layout(pad=0.3, w_pad=0.8)
out = RESULTS_DIR / "figs" / "repro-2d"
fig.savefig(f"{out}.pdf")
fig.savefig(f"{out}.png", dpi=150)
