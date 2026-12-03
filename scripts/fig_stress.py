"""Report figure: the 2D GradICON network on pairs that are not deformations of each other.

    uv run scripts/fig_stress.py      -> results/figs/stress-2d.{pdf,png}, results/stress-2d.json

Network: triangles-gradicon-e+0-ep20-s0 (Triangles and Circles, lambda0, 20 epochs). One pair per case, seed 0.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from gradicon import toys
from gradicon.experiments import load_net, load_run
from gradicon.metrics import fold_percent, inverse_consistency_error, jacobian_det, log_jacobian_stats
from gradicon.models import RESULTS_DIR, register, use_device

use_device()
net = load_net(load_run("triangles-gradicon-e+0-ep20-s0"))

CASES = {
    "lesion appears": toys.lesion_appears(),
    "lesion moves": toys.lesion_moves(),
    "contact": toys.touching(gap_b=0.0),
    "inverted contrast": toys.contrast_inverted(),
}
COLS = ["$A$", "$B$", r"$A\circ\Phi^{AB}$", r"$\det\nabla\Phi^{AB}$", r"$|\Phi^{AB}\circ\Phi^{BA}-\mathrm{Id}|$ (px)"]

fig, axes = plt.subplots(len(CASES), 5, figsize=(7.2, 1.5 * len(CASES) + 0.3))
metrics = {}
for i, (name, (A, B)) in enumerate(CASES.items()):
    r = register(net, A, B)
    det = jacobian_det(r["phi_AB"])[0].numpy()
    ic = inverse_consistency_error(r["phi_AB_fn"], r["phi_BA_fn"], r["identity"])[0].numpy()
    metrics[name] = {
        "dissimilarity": r["loss"].similarity_loss / 2,
        "folds_percent": fold_percent(r["phi_AB"]),
        "std_log_det": log_jacobian_stats(r["phi_AB"])["std_log_det"],
        "ic_mean_px": float(ic.mean()),
    }
    for ax, im in zip(axes[i, :3], [A[0, 0], B[0, 0], r["warped_A"][0, 0]]):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
    j = axes[i, 3].imshow(det, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=2.0))
    if (det <= 0).any():
        axes[i, 3].contour(det <= 0, levels=[0.5], colors="k", linewidths=0.5)
    plt.colorbar(j, ax=axes[i, 3], fraction=0.046, pad=0.02).ax.tick_params(labelsize=5)
    k = axes[i, 4].imshow(ic, cmap="magma")
    plt.colorbar(k, ax=axes[i, 4], fraction=0.046, pad=0.02).ax.tick_params(labelsize=5)
    axes[i, 0].set_ylabel(name, fontsize=7)
    for ax in axes[i]:
        ax.set_xticks([]); ax.set_yticks([])
for ax, t in zip(axes[0], COLS):
    ax.set_title(t, fontsize=7)
fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.3)
out = RESULTS_DIR / "figs" / "stress-2d"
fig.savefig(f"{out}.pdf", bbox_inches="tight")
fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight")
json.dump(metrics, open(RESULTS_DIR / "stress-2d.json", "w"), indent=2)
for name, m in metrics.items():
    print(f"{name:18s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
