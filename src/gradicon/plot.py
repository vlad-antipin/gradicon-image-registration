import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import TwoSlopeNorm

from gradicon.metrics import inverse_consistency_error, jacobian_det


def show_grid(ax, phi, lines=32, **kwargs):
    """Draw a 2D map phi [2, H, W] (coordinates in [0, 1], as in icon_registration) as a deformed grid."""
    phi = phi.detach().cpu()
    step = max(1, max(phi.shape[1:]) // lines)
    sizes = torch.tensor(phi.shape[1:], dtype=phi.dtype).view(2, 1, 1)
    rows, cols = (phi * (sizes - 1))[:, ::step, ::step]
    kwargs = {"color": "tab:orange", "linewidth": 0.7, **kwargs}
    ax.plot(cols, rows, **kwargs)
    ax.plot(cols.T, rows.T, **kwargs)


def show_jacobian(ax, phi, vmax=3.0, colorbar=True):
    """det(grad phi) of a 2D map [2, H, W]: blue = compression, red = expansion, black contour = folds (det <= 0)."""
    det = jacobian_det(phi[None])[0].numpy()
    im = ax.imshow(det, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=1.0, vmin=min(det.min(), 0.0), vmax=max(vmax, 1.01)))
    if (det <= 0).any():
        ax.contour(det <= 0, levels=[0.5], colors="k", linewidths=0.8)
    ax.set_title(rf"$\det\nabla\Phi$  (folds {100 * (det < 0).mean():.2f}%)")
    ax.axis("off")
    if colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046)
    return im


@torch.no_grad()
def show_registration(net, image_A, image_B, n=0):
    """A, B, A o phi_AB (should look like B) and phi_AB drawn on B, for the n-th pair of a batch."""
    net.eval()
    net(image_A, image_B)
    images = [image_A, image_B, net.warped_image_A, image_B]
    titles = ["A", "B", r"$A\circ\Phi_{AB}$", r"$\Phi_{AB}$ on B"]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, image, title in zip(axes, images, titles):
        ax.imshow(image[n, 0].cpu(), cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    show_grid(axes[3], net.phi_AB_vectorfield[n])
    return fig


def show_result(result, image_A, image_B, n=0, title=None):
    """Everything about one registered pair, from gradicon.models.register: the images, the warp, the residual,
    the deformed grid, the distortion heatmap and the inverse-consistency error |phi_AB o phi_BA - Id| (in pixels)."""
    A, B = image_A[n, 0].cpu(), image_B[n, 0].cpu()
    warped = result["warped_A"][n, 0]
    ic = inverse_consistency_error(result["phi_AB_fn"], result["phi_BA_fn"], result["identity"])[n].numpy()
    fig, axes = plt.subplots(1, 7, figsize=(24, 3.6))
    for ax, image, t in zip(axes[:3], [A, B, warped], ["A (source)", "B (target)", r"$A\circ\Phi_{AB}$"]):
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title(t)
        ax.axis("off")
    axes[3].imshow(warped - B, cmap="seismic", vmin=-1, vmax=1)
    axes[3].set_title(r"$A\circ\Phi_{AB} - B$")
    axes[3].axis("off")
    axes[4].imshow(B, cmap="gray", vmin=0, vmax=1)
    show_grid(axes[4], result["phi_AB"][n])
    axes[4].set_title(r"$\Phi_{AB}$ on B")
    axes[4].axis("off")
    show_jacobian(axes[5], result["phi_AB"][n])
    im = axes[6].imshow(ic, cmap="magma")
    axes[6].set_title(rf"$|\Phi_{{AB}}\circ\Phi_{{BA}} - Id|$, mean {ic.mean():.2f} px")
    axes[6].axis("off")
    plt.colorbar(im, ax=axes[6], fraction=0.046)
    if title:
        fig.suptitle(title, y=1.04)
    fig.tight_layout()
    return fig


def plot_history(history, input_shape, axes=None, label=None):
    """Similarity, regulariser and %|J| over training steps, from the list train() returns."""
    fields = history[0]._fields
    h = np.array(history)
    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(14, 3))
    axes[0].plot(h[:, fields.index("similarity_loss")], label=label)
    axes[0].set_title("similarity loss (1 - LNCC, both directions)")
    axes[1].plot(h[:, 1], label=label)
    axes[1].set_title(fields[1])
    axes[1].set_yscale("log")
    axes[2].plot(h[:, -1] / np.prod(input_shape[2:]) * 100, label=label)
    axes[2].set_title("%|J| (folds)")
    if label:
        axes[0].legend()
    return axes


def mid_slices(image, axis=None):
    """Middle slices of a 3D array along each axis (or one axis), for quick looks at the 3D volumes."""
    image = np.asarray(image)
    axes = range(3) if axis is None else [axis]
    return [np.take(image, image.shape[a] // 2, axis=a) for a in axes]
