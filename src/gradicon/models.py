import copy
from pathlib import Path

import icon_registration as icon
import torch
import unigradicon
from icon_registration import networks
from icon_registration.losses import BendingEnergyNet, DiffusionRegularizedNet
from icon_registration.pretrained_models.lung_ct import init_network

from gradicon.data import WEIGHTS_DIR

RESULTS_DIR = Path(__file__).parent.parent.parent / "results"

# Regularizers compared in Sec. 5.3, with lambda0 from the legend of Fig. 3 (Triangles and Circles).
# "svf" is not in the paper: diffeomorphic by construction (scaling and squaring, as in the 10 Nov lecture),
# with the diffusion penalty of Fig. 3 on the resulting map; lambda0 is a first guess, not tuned.
REGULARIZERS = {
    "bending": (BendingEnergyNet, 3e-4),
    "diffusion": (DiffusionRegularizedNet, 5.0),
    "icon": (icon.InverseConsistentNet, 1e3),
    "gradicon": (icon.GradientICON, 1.5),
    "svf": (DiffusionRegularizedNet, 1.0),
}
# lambda0 for DRIVE, from the second panel of Fig. 3.
REGULARIZERS_DRIVE = {"bending": 6e-4, "diffusion": 1.5, "icon": 1.5e3, "gradicon": 1.5, "svf": 1.0}


def use_device(name=None):
    """Point icon_registration at a device. It only detects CUDA by itself, so on a Mac it would use the CPU."""
    if name is None:
        if torch.cuda.is_available():
            name = "cuda"
        elif torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    icon.config.device = torch.device(name)
    return icon.config.device


def _atom(dimension, svf):
    """One atomic network Psi of Fig. 2: a tallUNet2 whose output is a displacement field, or a velocity field if svf."""
    unet = networks.tallUNet2(dimension=dimension)
    return icon.network_wrappers.SquaringVelocityField(unet) if svf else icon.FunctionFromVectorField(unet)


def make_net(input_shape, regularizer="gradicon", lmbda=None, similarity=None, levels=3):
    """Stage1 network of Sec. 4.1: a multi-resolution pyramid of tallUNet2, wrapped in a regularized loss.

    input_shape is (batch, 1, *spatial); lmbda defaults to the regularizer's lambda0. regularizer="svf" swaps every
    displacement field for an exponentiated velocity field (each step is then a diffeomorphism, up to discretisation).
    """
    dimension = len(input_shape) - 2
    svf = regularizer == "svf"
    inner_net = _atom(dimension, svf)
    for _ in range(levels - 1):
        inner_net = icon.TwoStepRegistration(
            icon.DownsampleRegistration(inner_net, dimension=dimension), _atom(dimension, svf)
        )
    loss, lmbda0 = REGULARIZERS[regularizer]
    net = loss(inner_net, similarity or icon.LNCC(sigma=5), lmbda0 if lmbda is None else lmbda)
    net.assign_identity_map(input_shape)
    return net.to(icon.config.device)


def train(net, d1, d2, epochs, lr=5e-5):
    """Adam on zipped batches of d1, d2; returns the list of ICONLoss per step."""
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    return icon.train_datasets(net, optimizer, d1, d2, epochs=epochs)


def save(net, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(net.regis_net.state_dict(), path)


def load(path, input_shape, regularizer="gradicon", lmbda=None, levels=3):
    """A network saved by save() (or by scripts/train2d.py), ready for inference."""
    net = make_net(input_shape, regularizer, lmbda, levels=levels)
    net.regis_net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.eval()


def register(net, image_A, image_B, finetune_steps=0, lr=2e-5):
    """One forward pass on a batch, optionally after instance optimization (Sec. 4.2, 50 steps in the paper).

    Returns a dict: the loss terms, warped images, both maps on the grid ([B, d, *spatial] in [0, 1]) and the map
    functions (to compose them). The network's weights are restored after instance optimization.
    """
    device = icon.config.device
    image_A, image_B = image_A.to(device), image_B.to(device)  # identity_map has batch 1 and broadcasts
    state = copy.deepcopy(net.state_dict()) if finetune_steps else None
    if finetune_steps:
        optimizer = torch.optim.Adam(net.parameters(), lr=lr)
        net.train()
        for _ in range(finetune_steps):
            optimizer.zero_grad()
            net(image_A, image_B).all_loss.backward()
            optimizer.step()
    net.eval()
    with torch.no_grad():
        loss = net(image_A, image_B)
        if isinstance(net, BendingEnergyNet):
            net.prepare_for_viz(image_A, image_B)  # bending/diffusion nets only compute phi_AB in forward
        out = {
            "loss": icon.losses.to_floats(loss),
            "warped_A": net.warped_image_A.detach().cpu(),
            "warped_B": net.warped_image_B.detach().cpu(),
            "phi_AB": net.phi_AB_vectorfield.detach().cpu(),
            "phi_BA": net.phi_BA_vectorfield.detach().cpu(),
            "phi_AB_fn": net.phi_AB,
            "phi_BA_fn": net.phi_BA,
            "identity": net.identity_map,
        }
    if state is not None:
        net.load_state_dict(state)
    return out


def percent_folds(net):
    """%|J|: percentage of pixels/voxels where the last computed phi_AB has a negative Jacobian."""
    return icon.losses.flips(net.phi_AB_vectorfield, in_percentage=True).item()


def pretrained(task):
    """The paper's trained GradICON network (Stage2) for "lung" (COPDGene), "brain" (HCP) or "knee" (OAI)."""
    net = init_network(task, pretrained=False)
    weights = torch.load(WEIGHTS_DIR / f"{task}_model_weights_step_2.trch", map_location="cpu")
    net.regis_net.load_state_dict(weights, strict=False)
    return net.to(icon.config.device).eval()


def pretrained_unigradicon():
    """uniGradICON (the authors' follow-up foundation model), for any 3D pair."""
    return unigradicon.get_unigradicon(weights_location=str(WEIGHTS_DIR / "unigradicon.trch"))


def pretrained_multigradicon(similarity="lncc"):
    """multiGradICON (multimodal follow-up). similarity="mind" for cross-modality pairs, as its README suggests."""
    loss_fn = unigradicon.make_sim(similarity)
    return unigradicon.get_multigradicon(loss_fn=loss_fn, weights_location=str(WEIGHTS_DIR / "multigradicon.trch"))
