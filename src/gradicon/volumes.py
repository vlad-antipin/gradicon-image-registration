"""3D registration with the pretrained networks (Sec. 5.5, 5.6, Tab. 2), on the local samples of data/.

register_volumes() wraps icon_registration.itk_wrapper.register_pair: images are resized to the network's grid,
registered (optionally with instance optimization, Sec. 4.2), and the maps come back as ITK transforms in
physical space. ITK convention: phi_AB maps points of B's space into A's space, so it resamples A onto B.
"""

import contextlib
import io
import time

import itk
import matplotlib.pyplot as plt
import numpy as np
import unigradicon
from icon_registration.itk_wrapper import register_pair
from icon_registration.pretrained_models import brain_network_preprocess, lung_network_preprocess

from gradicon import data
from gradicon.metrics import jacobian_det, log_jacobian_stats, mtre
from gradicon.models import pretrained, pretrained_multigradicon, pretrained_unigradicon

MODELS = {
    "lung": lambda: pretrained("lung"),
    "brain": lambda: pretrained("brain"),
    "knee": lambda: pretrained("knee"),
    "unigradicon": pretrained_unigradicon,
    "multigradicon": pretrained_multigradicon,
}


def register_volumes(net, image_A, image_B, finetune_steps=None, quiet=True):
    """Register two preprocessed itk images. Returns transforms, the warped A, folds and log-Jacobian stats."""
    start = time.time()
    out = io.StringIO()
    with contextlib.redirect_stdout(out) if quiet else contextlib.nullcontext():
        phi_AB, phi_BA, loss = register_pair(net, image_A, image_B, finetune_steps=finetune_steps, return_artifacts=True)
    seconds = time.time() - start
    warped = itk.resample_image_filter(image_A, transform=phi_AB, reference_image=image_B, use_reference_image=True)
    return {
        "phi_AB": phi_AB,
        "phi_BA": phi_BA,
        "warped_A": warped,
        "similarity_loss": float(loss.similarity_loss),
        "seconds": seconds,
        "det": jacobian_det(net.phi_AB_vectorfield)[0].numpy(),  # on the network's grid
        **log_jacobian_stats(net.phi_AB_vectorfield),
    }


# ---------- the three local datasets, preprocessed as the paper does ----------

def dirlab_copd1(for_model="lung"):
    """DirLab copd1 (A = inspiration, B = expiration), lung ROI, HU clamped to [-1000, 0] -> [0, 1] (Sec. 5.1).

    uniGradICON's README preprocesses lung CT the same way (CT window, lung mask).
    """
    c = data.load_dirlab_copd1()
    if for_model == "lung":
        A, B = lung_network_preprocess(c["insp"], c["insp_mask"]), lung_network_preprocess(c["exp"], c["exp_mask"])
    else:
        A = unigradicon.preprocess(c["insp"], "ct", c["insp_mask"], ct_window=(-1000, 0))
        B = unigradicon.preprocess(c["exp"], "ct", c["exp_mask"], ct_window=(-1000, 0))
    return A, B, c["insp_points"], c["exp_points"]


def hcp_pair(for_model="brain"):
    """Two skull-stripped HCP T1w brains. The paper's network takes them scaled to max 0.9; uniGradICON, MRI quantiles."""
    A, B = data.load_hcp_pair()
    if for_model == "brain":
        return brain_network_preprocess(A), brain_network_preprocess(B)
    return unigradicon.preprocess(A, "mri"), unigradicon.preprocess(B, "mri")


def oai_pair(i=0, j=1):
    """Two RIGHT OAI knees, 1st/99th percentiles -> [0, 1] (Sec. 5.1). LEFT knees would need flipping first."""
    paths = [p for p in data.oai_paths() if "RIGHT" in p.name]
    read = lambda p: unigradicon.preprocess(itk.imread(str(p), itk.F), "mri", quantile_range=(0.01, 0.99))
    return read(paths[i]), read(paths[j])


def evaluate_dirlab(net, for_model="lung", finetune_steps=None):
    A, B, insp_points, exp_points = dirlab_copd1(for_model)
    r = register_volumes(net, A, B, finetune_steps)
    r["mtre_exp_to_insp"] = mtre(r["phi_AB"], exp_points, insp_points)  # points of B (exp) mapped into A (insp)
    r["mtre_insp_to_exp"] = mtre(r["phi_BA"], insp_points, exp_points)
    r["mtre_initial"] = float(np.linalg.norm(np.asarray(insp_points) - np.asarray(exp_points), axis=1).mean())
    return A, B, r


# ---------- figures ----------

def show_volumes(A, B, result, axis=1, title=None):
    """Middle slice along `axis` (numpy order z, y, x): A, B, A o phi, |A o phi - B| and det(grad phi) (network grid)."""
    vols = [np.asarray(A), np.asarray(B), np.asarray(result["warped_A"])]
    take = lambda v: np.take(v, v.shape[axis] // 2, axis=axis)
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, v, t in zip(axes, vols, ["A (source)", "B (target)", r"$A\circ\Phi_{AB}$"]):
        ax.imshow(take(v), cmap="gray", origin="lower")
        ax.set_title(t)
    axes[3].imshow(np.abs(take(vols[2]) - take(vols[1])), cmap="magma", origin="lower")
    axes[3].set_title(r"$|A\circ\Phi_{AB} - B|$")
    # the network grid has numpy's axis order (register_pair feeds np.array(image) to torch), only resized
    im = axes[4].imshow(take(result["det"]), cmap="RdBu_r", vmin=0, vmax=2, origin="lower", aspect="auto")
    axes[4].set_title(rf"$\det\nabla\Phi$ (folds {result['folds_percent']:.4f}%)")
    plt.colorbar(im, ax=axes[4], fraction=0.046)
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return fig
