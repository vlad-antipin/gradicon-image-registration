"""Report figure: one HCP brain pair with inverted target contrast, uniGradICON vs multiGradICON.

    uv run scripts/fig_inverted3d.py   -> results/figs/hcp-inverted.{pdf,png}

Middle coronal slice (numpy axis 1). det(grad phi) is shown on the network grid.
"""
import itk
import matplotlib.pyplot as plt
import numpy as np

from gradicon.models import RESULTS_DIR, use_device
from gradicon.volumes import MODELS, hcp_pair, register_volumes

use_device()
A, B = hcp_pair("unigradicon")
b = np.asarray(B)
B_inv = itk.image_from_array(np.where(b > 0, 1.0 - b, 0.0).astype(np.float32))
B_inv.CopyInformation(B)
results = {name: register_volumes(MODELS[name](), A, B_inv) for name in ("unigradicon", "multigradicon")}

mid = lambda v: np.take(v, v.shape[1] // 2, axis=1)
gray = dict(cmap="gray", origin="lower")
det = dict(cmap="RdBu_r", vmin=0, vmax=2, origin="lower", aspect="auto")
panels = [
    (np.asarray(A), gray, "$A$"),
    (np.asarray(B_inv), gray, "$B$ (inverted)"),
    (np.asarray(results["unigradicon"]["warped_A"]), gray, r"$A\circ\Phi^{AB}$, uniGradICON"),
    (np.asarray(results["multigradicon"]["warped_A"]), gray, r"$A\circ\Phi^{AB}$, multiGradICON"),
    (results["unigradicon"]["det"], det, r"$\det\nabla\Phi^{AB}$, uni"),
    (results["multigradicon"]["det"], det, r"$\det\nabla\Phi^{AB}$, multi"),
]
fig, axes = plt.subplots(1, 6, figsize=(7.2, 1.45))
for ax, (v, style, title) in zip(axes, panels):
    ax.imshow(mid(v), **style)
    ax.set_title(title, fontsize=5.5)
    ax.axis("off")
fig.tight_layout(pad=0.1, w_pad=0.2)
out = RESULTS_DIR / "figs" / "hcp-inverted"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(f"{out}.pdf", bbox_inches="tight", dpi=300)
fig.savefig(f"{out}.png", bbox_inches="tight", dpi=150)
for name, r in results.items():
    print(f"{name:14s} folds {r['folds_percent']:.4f}%")
