"""Edits that turn any image into a test pair: B = edit(A). For checking an idea quickly on toys, DRIVE or 3D volumes.

Images are tensors [1, 1, *spatial] (2D or 3D) with values in [0, 1]. Positions and sizes are fractions of the image
(center=(0.5, 0.5) is the middle; axis order is the tensor's: rows then columns, or z, y, x in 3D).
3D itk volumes: to_tensor(volume) -> edit -> to_itk(tensor, like=volume) -> gradicon.volumes.register_volumes.

    from gradicon import edits as E
    B = E.add_blob(A, center=(0.5, 0.6), radius=0.05)                  # a lesion appears
    B = E.chain(A, E.elastic, lambda x: E.add_blob(x, (0.5, 0.6), 0.05))  # deformation + lesion
"""

import math

import elasticdeform
import itk
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------- coordinates and masks

def coords(shape):
    """Fractional coordinates of every pixel, one [*spatial] tensor per axis, in [0, 1]."""
    axes = [torch.linspace(0, 1, n) for n in shape]
    return torch.meshgrid(*axes, indexing="ij")


def ball(shape, center, radius, soft=40.0):
    """Soft disk / ball mask [1, 1, *shape] in [0, 1]. soft=None gives a hard mask."""
    dist = torch.sqrt(sum((c - x) ** 2 for c, x in zip(coords(shape), center)))
    mask = (dist < radius).float() if soft is None else (torch.tanh(-soft * (dist - radius)) + 1) / 2
    return mask[None, None]


def box(shape, lo, hi):
    """Hard box mask [1, 1, *shape] between fractional corners lo and hi."""
    inside = torch.ones(shape, dtype=torch.bool)
    for c, a, b in zip(coords(shape), lo, hi):
        inside &= (c >= a) & (c <= b)
    return inside.float()[None, None]


def wedge(shape, center, start, width):
    """2D angular sector mask around center, angles in radians."""
    x, y = coords(shape)
    angle = (torch.atan2(y - center[1], x - center[0]) - start) % (2 * math.pi)
    return (angle < width).float()[None, None]


def spatial(image):
    return tuple(image.shape[2:])


# ---------------------------------------------------------------- intensity edits

def add_blob(image, center, radius, value=1.0, soft=40.0):
    """Paint a blob of intensity `value` (a lesion, a tumour; value < background for a dark one)."""
    m = ball(spatial(image), center, radius, soft)
    return image * (1 - m) + value * m


def add_ring(image, center, radius, value=1.0, soft=40.0):
    """A hollow circle like the Triangles-and-Circles shapes."""
    dist = torch.sqrt(sum((c - x) ** 2 for c, x in zip(coords(spatial(image)), center)))
    ring = (1 - torch.tanh(-soft * (dist - radius)) ** 2)[None, None]
    return torch.maximum(image, value * ring)


def erase(image, mask, value=0.0):
    """Set the masked region to `value` (resection, missing part)."""
    return image * (1 - mask) + value * mask


def invert(image, mask=None):
    """1 - image (inside mask if given, e.g. the brain): a crude stand-in for another modality."""
    inv = 1 - image
    return inv if mask is None else image * (1 - mask) + inv * mask


def gamma(image, g=0.5):
    """Monotone intensity change (same anatomy, other scanner/protocol). LNCC is invariant to affine changes only."""
    return image.clamp(0, 1) ** g


def noise(image, std=0.05, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (image + std * torch.randn(image.shape, generator=g)).clamp(0, 1)


def blur(image, sigma=2.0):
    k = int(4 * sigma) | 1
    x = torch.arange(k) - k // 2
    w = torch.exp(-(x**2) / (2 * sigma**2))
    w = w / w.sum()
    out = image
    for d in range(image.dim() - 2):
        shape = [1, 1] + [1] * (image.dim() - 2)
        shape[2 + d] = k
        conv = F.conv2d if image.dim() == 4 else F.conv3d
        out = conv(out, w.view(shape), padding="same")
    return out


# ---------------------------------------------------------------- geometric edits

def affine(image, matrix, translation=None):
    """Resample: out(p) = image(M p - t) around the centre, so content moves by t (fractions) and is mapped by M^-1.
    M acts on normalized coordinates, so on a non-square image a rotation is slightly anisotropic. Zero padding."""
    d = image.dim() - 2
    M = torch.as_tensor(matrix, dtype=torch.float32)
    t = torch.zeros(d) if translation is None else torch.as_tensor(translation, dtype=torch.float32) * 2
    # affine_grid works in normalized coords [-1, 1] with axes reversed (x = last axis)
    theta = torch.zeros(1, d, d + 1)
    theta[0, :, :d] = torch.flip(M, [0, 1])
    theta[0, :, d] = -torch.flip(t, [0])
    grid = F.affine_grid(theta, list(image.shape), align_corners=True)
    return F.grid_sample(image, grid, align_corners=True, padding_mode="zeros")


def translate(image, shift):
    """Move the content by `shift` (fractions, per axis)."""
    return affine(image, torch.eye(image.dim() - 2), shift)


def rotate(image, angle):
    """2D rotation of the content by `angle` radians around the centre."""
    c, s = math.cos(angle), math.sin(angle)
    return affine(image, [[c, -s], [s, c]])


def scale(image, factor):
    """Isotropic zoom of the content (factor > 1 enlarges)."""
    return affine(image, torch.eye(image.dim() - 2) / factor)


def elastic(image, sigma=8.0, points=3, seed=0):
    """Random smooth deformation (elasticdeform, as the DRIVE pairs of the paper). sigma in pixels."""
    np.random.seed(seed)
    out = elasticdeform.deform_random_grid(image[0, 0].numpy(), sigma=sigma, points=points, order=1)
    return torch.tensor(out, dtype=torch.float32)[None, None].clamp(0, 1)


def move_region(image, mask, shift):
    """Move only the masked content by `shift`, fill its old place with what is under it (0): a metastasis that moved."""
    moved = translate(image * mask, shift)
    moved_mask = translate(mask, shift)
    return image * (1 - mask) * (1 - moved_mask) + moved


def chain(image, *edits):
    """Apply edits in order: chain(A, elastic, lambda x: add_blob(x, (0.5, 0.5), 0.05))."""
    for e in edits:
        image = e(image)
    return image


# ---------------------------------------------------------------- 2D <-> networks, 3D <-> itk

def resize(image, shape):
    mode = "bilinear" if image.dim() == 4 else "trilinear"
    return F.interpolate(image, size=tuple(shape), mode=mode, align_corners=False)


def to_tensor(volume):
    """itk image -> tensor [1, 1, z, y, x] (numpy order)."""
    return torch.tensor(np.asarray(volume), dtype=torch.float32)[None, None]


def to_itk(tensor, like):
    """tensor [1, 1, z, y, x] -> itk image with the spacing, origin and direction of `like`."""
    out = itk.image_from_array(tensor[0, 0].numpy().astype(np.float32))
    out.CopyInformation(like)
    return out
