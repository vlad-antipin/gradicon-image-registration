"""Report figure: the 2D GradICON network on pairs outside the model.

    uv run scripts/fig_stress.py               -> plot from results/stress-2d.npz (computed if missing)
    uv run scripts/fig_stress.py --recompute   -> register the pairs again, then plot

Outputs: results/stress-2d.npz, results/stress-2d.json, results/figs/stress-2d-grad.{pdf,png}.
Network: triangles-gradicon-e+0-ep20-s0.
"""

import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from gradicon.models import RESULTS_DIR

DATA = RESULTS_DIR / "stress-2d.npz"
NUMBERS = RESULTS_DIR / "stress-2d.json"
FIG = RESULTS_DIR / "figs" / "stress-2d-grad"
CASES = ["lesion appears", "lesion moves", "contact", "inverted contrast"]
FLAT = 1e-3


def compute():
    import icon_registration as icon
    import torch

    from gradicon import toys
    from gradicon.experiments import load_net, load_run
    from gradicon.metrics import fold_percent, inverse_consistency_error, jacobian, jacobian_det, log_jacobian_stats
    from gradicon.models import register, use_device

    use_device()
    net = load_net(load_run("triangles-gradicon-e+0-ep20-s0"))
    pairs = {
        "lesion appears": toys.lesion_appears(),
        "lesion moves": toys.lesion_moves(),
        "contact": toys.touching(gap_b=0.0),
        "inverted contrast": toys.contrast_inverted(),
    }
    lncc = icon.LNCC(sigma=5)
    arrays, numbers = {}, {}
    for i, name in enumerate(CASES):
        A, B = pairs[name]
        r = register(net, A, B)
        with torch.no_grad():
            round_trip = r["phi_AB_fn"](r["phi_BA_fn"](r["identity"])).cpu().float()
            warped = torch.as_tensor(r["warped_A"]).float().cpu()
            Bt = torch.as_tensor(B).float().cpu()
            local_lncc = lncc.calculate_lncc(warped, Bt)[0, 0].numpy()
            std_B = torch.sqrt(torch.relu(lncc.blur(Bt * Bt) - lncc.blur(Bt) ** 2))[0, 0].numpy()
        grad_ic = (jacobian(round_trip)[0] - torch.eye(2)).pow(2).sum((-1, -2)).sqrt().numpy()
        ic = inverse_consistency_error(r["phi_AB_fn"], r["phi_BA_fn"], r["identity"])[0].numpy()
        det = jacobian_det(r["phi_AB"])[0].numpy()
        flat = std_B < FLAT
        arrays.update({f"{i}_A": np.asarray(A[0, 0]), f"{i}_B": np.asarray(B[0, 0]),
                       f"{i}_warped": np.asarray(r["warped_A"][0, 0]), f"{i}_det": det, f"{i}_ic": ic,
                       f"{i}_grad_ic": grad_ic, f"{i}_lncc": local_lncc, f"{i}_std_B": std_B})
        numbers[name] = {
            "dissimilarity": r["loss"].similarity_loss / 2,
            "folds_percent": fold_percent(r["phi_AB"]),
            "std_log_det": log_jacobian_stats(r["phi_AB"])["std_log_det"],
            "ic_mean_px": float(ic.mean()),
            "flat_fraction": float(flat.mean()),
            "ic_px_flat": float(ic[flat].mean()), "ic_px_structure": float(ic[~flat].mean()),
            "grad_ic_flat": float(grad_ic[flat].mean()), "grad_ic_structure": float(grad_ic[~flat].mean()),
        }
    np.savez_compressed(DATA, **arrays)
    json.dump(numbers, open(NUMBERS, "w"), indent=2)
    for name, m in numbers.items():
        print(f"{name:18s} " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))


def plot():
    d = np.load(DATA)
    cols = ["source $A$", "target $B$", r"$A\circ\Phi^{AB}$", r"$\det\nabla\Phi^{AB}(x)$",
            r"$\|\nabla(\Phi^{AB}\circ\Phi^{BA})(x)-I\|_F$", "local LNCC"]
    fig, axes = plt.subplots(len(CASES), len(cols), figsize=(7.4, 5.0), layout="constrained")
    for i, name in enumerate(CASES):
        for ax, key in zip(axes[i, :3], ["A", "B", "warped"]):
            ax.imshow(d[f"{i}_{key}"], cmap="gray", vmin=0, vmax=1)
        det = d[f"{i}_det"]
        hd = axes[i, 3].imshow(det, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=2.0))
        if (det <= 0).any():
            axes[i, 3].contour(det <= 0, levels=[0.5], colors="k", linewidths=0.5)
        hg = axes[i, 4].imshow(d[f"{i}_grad_ic"], cmap="magma", vmin=0)
        fig.colorbar(hg, ax=axes[i, 4], fraction=0.05, pad=0.02).ax.tick_params(labelsize=5)
        hl = axes[i, 5].imshow(d[f"{i}_lncc"], cmap="RdBu_r", vmin=-1, vmax=1)
        axes[i, 0].set_ylabel(name, fontsize=7)
        for ax in axes[i]:
            ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(hd, ax=axes[:, 3], fraction=0.05, pad=0.02, location="bottom", shrink=0.9).ax.tick_params(labelsize=5)
    fig.colorbar(hl, ax=axes[:, 5], fraction=0.05, pad=0.02, location="bottom", shrink=0.9).ax.tick_params(labelsize=5)
    for ax, t in zip(axes[0], cols):
        ax.set_title(t, fontsize=7)
    fig.savefig(f"{FIG}.pdf", bbox_inches="tight")
    fig.savefig(f"{FIG}.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    if "--recompute" in sys.argv or not DATA.exists():
        compute()
    plot()
