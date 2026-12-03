"""Check an idea in one call: run several trained networks on the same pair, one figure + one metrics table.

    from gradicon.probe import zoo, probe, sample
    from gradicon import edits as E
    nets = zoo()                                   # every trained 2D network: {"gradicon": net, "icon": net, ...}
    A = sample("triangles")                        # or sample("drive"), or any [1, 1, H, W] tensor in [0, 1]
    B = E.add_blob(E.elastic(A), (0.5, 0.5), 0.05)
    table = probe(A, B, nets, finetune_steps=0, title="lesion appears")

Images are resized to each network's grid. Metrics per network (on the forward map phi_AB):
    dissim     1 - LNCC averaged over both directions (the paper's similarity)
    folds%     %|J|, voxels with det(grad phi) < 0
    ic_px      mean |phi_AB o phi_BA - Id| in pixels (inverse-consistency error)
    std_logJ   spread of log det(grad phi) (how unevenly the map compresses / expands)
    max_disp   largest displacement in pixels
"""

import matplotlib.pyplot as plt
import numpy as np
import torch

from gradicon import data, edits
from gradicon.experiments import all_runs, load_net
from gradicon.metrics import fold_percent, inverse_consistency_error, jacobian_det, log_jacobian_stats, to_voxels
from gradicon.models import register
from gradicon.plot import show_grid, show_jacobian


def zoo(dataset="triangles", epochs=20, regularizers=("gradicon", "icon", "svf", "diffusion", "bending"), exponent=0):
    """Trained networks with lambda = lambda0 * 2^exponent, loaded from results/runs; missing ones are skipped."""
    nets = {}
    for reg in regularizers:
        runs = all_runs(f"{dataset}-{reg}-e{exponent:+d}-ep{epochs}-*")
        if runs:
            nets[reg] = load_net(runs[0])
    if not nets:
        raise FileNotFoundError(f"no {dataset} runs with {epochs} epochs: uv run scripts/train2d.py --reg gradicon --epochs {epochs}")
    return nets


def sample(dataset="triangles", i=0, seed=0):
    """One image of the training distribution, [1, 1, H, W]: a Triangles-and-Circles shape or a DRIVE vessel mask."""
    if dataset == "triangles":
        from gradicon import toys

        p = toys.random_params(np.random.default_rng(seed))
        return torch.tensor(toys.shape(**p), dtype=torch.float32)[None, None]
    if dataset == "drive":
        images, _ = data.drive(batch_size=1)
        return list(images)[i][0]
    raise ValueError(dataset)


def metrics(result):
    phi = result["phi_AB"]
    ic = inverse_consistency_error(result["phi_AB_fn"], result["phi_BA_fn"], result["identity"])
    disp = (to_voxels(phi) - to_voxels(result["identity"].cpu())).norm(dim=1)
    return {
        "dissim": result["loss"].similarity_loss / 2,
        "folds%": fold_percent(phi),
        "ic_px": ic.mean().item(),
        "std_logJ": log_jacobian_stats(phi)["std_log_det"],
        "max_disp": disp.max().item(),
    }


def probe(A, B, nets, finetune_steps=0, title=None, show=True, similarity=None):
    """Register (A, B) with every network in `nets`; returns {name: metrics}. similarity replaces the loss's
    similarity during instance optimization (e.g. toys.MaskedSimilarity), then is restored."""
    results, table = {}, {}
    for name, net in nets.items():
        shape = net.identity_map.shape[2:]
        a, b = edits.resize(A, shape), edits.resize(B, shape)
        original = net.similarity
        if similarity is not None:
            net.similarity = similarity
        try:
            results[name] = (a, b, register(net, a, b, finetune_steps=finetune_steps))
        finally:
            net.similarity = original
        table[name] = metrics(results[name][2])
    if show:
        _figure(results, title)
        print_table(table)
    return table


def print_table(table):
    cols = list(next(iter(table.values())).keys())
    print(f"{'':10s}" + "".join(f"{c:>10s}" for c in cols))
    for name, row in table.items():
        print(f"{name:10s}" + "".join(f"{row[c]:10.4f}" for c in cols))


def _figure(results, title):
    n = len(results)
    fig, axes = plt.subplots(n + 1, 5, figsize=(17, 3.3 * (n + 1)), squeeze=False)
    a, b, _ = next(iter(results.values()))
    for ax, im, t in zip(axes[0], [a, b, (b - a).abs()], ["A", "B", r"$|B - A|$"]):
        ax.imshow(im[0, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(t)
    for ax in axes[0]:
        ax.axis("off")
    for row, (name, (a, b, r)) in zip(axes[1:], results.items()):
        row[0].imshow(r["warped_A"][0, 0], cmap="gray", vmin=0, vmax=1)
        row[0].set_title(rf"{name}: $A\circ\Phi_{{AB}}$")
        row[1].imshow(r["warped_A"][0, 0] - b[0, 0], cmap="seismic", vmin=-1, vmax=1)
        row[1].set_title(r"$A\circ\Phi_{AB} - B$")
        row[2].imshow(b[0, 0], cmap="gray", vmin=0, vmax=1)
        show_grid(row[2], r["phi_AB"][0])
        row[2].set_title(r"$\Phi_{AB}$ on B")
        show_jacobian(row[3], r["phi_AB"][0], colorbar=False)
        ic = inverse_consistency_error(r["phi_AB_fn"], r["phi_BA_fn"], r["identity"])[0]
        row[4].imshow(ic, cmap="magma")
        row[4].set_title(rf"$|\Phi_{{AB}}\circ\Phi_{{BA}} - Id|$ (mean {ic.mean():.2f} px)")
        for ax in row:
            ax.axis("off")
    if title:
        fig.suptitle(title, y=1.0)
    fig.tight_layout()
    return fig
