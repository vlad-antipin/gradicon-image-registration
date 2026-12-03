"""What the paper measures (%|J|, Dice, mTRE) and what it does not show (where the map folds or is inconsistent).

Maps follow icon_registration: a tensor phi [B, d, *spatial] of coordinates in [0, 1], axis i of phi indexing
spatial axis i. Everything here is converted to voxel units first, so a determinant of 1 means volume preserved.
"""

import numpy as np
import torch


def to_voxels(phi):
    """phi in [0, 1] coordinates -> voxel coordinates (component i scaled by size_i - 1)."""
    sizes = torch.tensor(phi.shape[2:], dtype=phi.dtype, device=phi.device) - 1
    return phi * sizes.view(1, -1, *[1] * (phi.dim() - 2))


def jacobian(phi):
    """Jacobian matrix of the map, by central differences in voxel units: [B, *spatial, d, d], J[..., i, j] = d phi_i / d x_j."""
    phi = to_voxels(phi)
    d = phi.shape[1]
    grads = [torch.stack(torch.gradient(phi[:, i], dim=list(range(1, d + 1))), dim=-1) for i in range(d)]
    return torch.stack(grads, dim=-2)


def jacobian_det(phi):
    """det(grad phi) per voxel [B, *spatial]: <1 compression, >1 expansion, <=0 a fold. The "distortion heatmap"."""
    return torch.linalg.det(jacobian(phi.detach().float().cpu()))


def fold_percent(phi):
    """%|J|, the paper's regularity measure: percentage of voxels with det(grad phi) < 0.

    icon_registration.losses.flips counts the same thing with forward differences; the two agree up to the stencil.
    """
    return (jacobian_det(phi) < 0).float().mean().item() * 100


def log_jacobian_stats(phi):
    """Mean and std of log det(grad phi) over non-folded voxels: the usual summary of how much a map compresses or expands."""
    det = jacobian_det(phi)
    log = torch.log(det[det > 0])
    return {"mean_log_det": log.mean().item(), "std_log_det": log.std().item(), "folds_percent": fold_percent(phi)}


def inverse_consistency_error(phi_AB, phi_BA, identity_map):
    """|phi_AB(phi_BA(x)) - x| per voxel, in voxels [B, *spatial]. phi_AB, phi_BA are the functions the network returns.

    ICON penalises the square of this; GradICON penalises only its gradient, so a constant offset here costs nothing.
    """
    with torch.no_grad():
        error = to_voxels(phi_AB(phi_BA(identity_map))) - to_voxels(identity_map)
    return error.norm(dim=1).cpu()


def dice(seg_a, seg_b, labels=None):
    """Mean Dice over labels (default: every nonzero label present in seg_b). Arrays or tensors of integer labels."""
    seg_a, seg_b = np.asarray(seg_a), np.asarray(seg_b)
    labels = [l for l in np.unique(seg_b) if l != 0] if labels is None else labels
    scores = []
    for l in labels:
        a, b = seg_a == l, seg_b == l
        denominator = a.sum() + b.sum()
        if denominator:
            scores.append(2 * (a & b).sum() / denominator)
    return float(np.mean(scores))


def mtre(itk_transform, fixed_points, moving_points):
    """Mean target registration error (mm): distance between T(fixed landmark) and its moving counterpart.

    ITK convention: phi_AB returned by register_pair maps points of B's space into A's space.
    """
    warped = np.array([itk_transform.TransformPoint(tuple(map(float, p))) for p in fixed_points])
    return float(np.linalg.norm(warped - np.asarray(moving_points), axis=1).mean())
