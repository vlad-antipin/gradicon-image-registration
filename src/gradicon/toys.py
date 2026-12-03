"""Pathological 2D pairs, drawn like Triangles and Circles, to probe what GradICON assumes.

The paper's toy data are hollow shapes, centre in [0.4, 0.7]^2, radius in [0.2, 0.4], 128x128 (icon_registration.data).
Each case below breaks one assumption of diffeomorphic registration, and returns (A, B) as [N, 1, H, W] tensors
in [0, 1], ready for a network trained on Triangles and Circles:

    lesion_appears     B has a structure A does not have (tumour, new lesion)      -> no correspondence exists
    lesion_grows       a blob inside the shape grows (mass effect)                  -> large local expansion
    lesion_moves       a bright blob moves, the outline does not (metastasis)       -> intensity dominates the fit
    touching           two shapes apart in A touch in B                             -> topology change of the foreground
    large_shift        the same shape translated far outside the training range    -> no pre-registration
    rotation           the same shape rotated                                       -> large non-local motion
    contrast_inverted  B = 1 - A (stand-in for another modality)                    -> LNCC sign, multiGradICON's point
    part_missing       a wedge of the outline removed (resection)                   -> missing correspondence
"""

import numpy as np
import torch

SIZE = 128


def grid(size=SIZE):
    x, y = np.mgrid[0 : 1 : size * 1j, 0 : 1 : size * 1j]
    return x, y


def shape(cx, cy, r, kind="circle", theta=0.0, hollow=True, size=SIZE):
    """One shape, same formula as icon_registration.data.get_dataset_triangles. Returns [size, size] in [0, 1]."""
    x, y = grid(size)
    if kind == "circle":
        sdf = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
    else:
        sdf = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r * np.cos(np.pi / 3) / np.cos(
            (np.arctan2(x - cx, y - cy) + theta) % (2 * np.pi / 3) - np.pi / 3
        )
    image = np.tanh(-40 * sdf)
    return 1 - image**2 if hollow else (image + 1) / 2


def blob(cx, cy, r, size=SIZE):
    """A filled disk with a soft edge, values in [0, 1]."""
    x, y = grid(size)
    return (np.tanh(-40 * (np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r)) + 1) / 2


def _pair(a, b):
    to = lambda im: torch.tensor(np.clip(im, 0, 1), dtype=torch.float32)[None, None]
    return to(a), to(b)


def random_params(rng):
    """Centre, radius, rotation and kind drawn like the training set."""
    return dict(
        cx=rng.uniform(0.4, 0.7), cy=rng.uniform(0.4, 0.7), r=rng.uniform(0.2, 0.4),
        theta=rng.uniform(0, 2 * np.pi), kind=rng.choice(["circle", "triangle"]),
    )


def lesion_appears(seed=0, r_lesion=0.06, hollow_lesion=False):
    """Same shape in A and B, plus a lesion inside it in B only."""
    p = random_params(np.random.default_rng(seed))
    a = shape(**p)
    lesion = blob(p["cx"], p["cy"], r_lesion)
    if hollow_lesion:
        lesion = shape(p["cx"], p["cy"], r_lesion)
    return _pair(a, np.maximum(a, lesion))


def lesion_grows(seed=0, r_from=0.04, r_to=0.12):
    """A blob inside the shape grows from r_from to r_to; the outline is unchanged."""
    p = random_params(np.random.default_rng(seed))
    a = np.maximum(shape(**p), blob(p["cx"], p["cy"], r_from))
    b = np.maximum(shape(**p), blob(p["cx"], p["cy"], r_to))
    return _pair(a, b)


def lesion_moves(seed=0, r_lesion=0.06, shift=(0.1, 0.0)):
    """A bright blob moves inside a fixed outline. The right answer for the anatomy is the identity."""
    p = random_params(np.random.default_rng(seed))
    outline = shape(**p)
    a = np.maximum(outline, blob(p["cx"], p["cy"], r_lesion))
    b = np.maximum(outline, blob(p["cx"] + shift[0], p["cy"] + shift[1], r_lesion))
    return _pair(a, b)


def touching(gap_a=0.12, gap_b=0.0, r=0.15, hollow=True):
    """Two circles side by side: separated by gap_a in A, by gap_b in B (0 = touching, <0 = overlapping)."""
    c = 0.5
    def two(gap):
        d = r + gap / 2
        return np.maximum(shape(c, c - d, r, hollow=hollow), shape(c, c + d, r, hollow=hollow))
    return _pair(two(gap_a), two(gap_b))


def large_shift(seed=0, shift=(0.0, 0.3)):
    """The same shape, translated by shift (in units of the image width)."""
    p = random_params(np.random.default_rng(seed))
    p["r"] = min(p["r"], 0.2)
    p_b = dict(p, cx=p["cx"] - shift[0] / 2, cy=p["cy"] - shift[1] / 2)
    p_a = dict(p, cx=p["cx"] + shift[0] / 2, cy=p["cy"] + shift[1] / 2)
    return _pair(shape(**p_a), shape(**p_b))


def rotation(seed=0, angle=np.pi / 4):
    """The same triangle, rotated by angle (a triangle is symmetric under 2 pi / 3, so the true answer is ambiguous)."""
    p = dict(random_params(np.random.default_rng(seed)), kind="triangle")
    return _pair(shape(**p), shape(**dict(p, theta=p["theta"] + angle)))


def contrast_inverted(seed=0, warp=True):
    """B is a different random shape of the training distribution, drawn with inverted contrast."""
    rng = np.random.default_rng(seed)
    a = shape(**random_params(rng))
    b = shape(**random_params(rng)) if warp else a
    return _pair(a, 1 - b)


def part_missing(seed=0, start=0.0, width=np.pi / 2):
    """Same shape; in B a wedge of angular width `width` starting at `start` is erased."""
    p = random_params(np.random.default_rng(seed))
    a = shape(**p)
    x, y = grid()
    angle = (np.arctan2(y - p["cy"], x - p["cx"]) - start) % (2 * np.pi)
    return _pair(a, np.where(angle < width, 0.0, a))


CASES = {
    "lesion_appears": lesion_appears,
    "lesion_grows": lesion_grows,
    "lesion_moves": lesion_moves,
    "touching": touching,
    "large_shift": large_shift,
    "rotation": rotation,
    "contrast_inverted": contrast_inverted,
    "part_missing": part_missing,
}


class MaskedSimilarity:
    """Wrap an icon_registration similarity (LNCC, SSD) so it only counts pixels where mask == 1.

    The course's answer to a lesion with no counterpart: "mark the region as without correspondence".
    Both directions of the loss share the mask, so pass the union of the lesion's positions in A and B.
        net.similarity = MaskedSimilarity(icon.LNCC(sigma=5), mask)   # then register(..., finetune_steps=50)
    """

    def __init__(self, base, mask):
        self.base, self.mask = base, mask

    def __call__(self, image_A, image_B):
        mask = self.mask.to(image_B.device).expand_as(image_B)
        return self.base(image_A, image_B, mask_B=mask)


def lesion_mask(seed=0, r_lesion=0.06, shift=(0.1, 0.0), margin=0.02):
    """1 outside both positions of the moving lesion of lesion_moves(seed, ...), 0 inside: [1, 1, H, W]."""
    p = random_params(np.random.default_rng(seed))
    x, y = grid()
    inside = np.zeros_like(x, dtype=bool)
    for cx, cy in ((p["cx"], p["cy"]), (p["cx"] + shift[0], p["cy"] + shift[1])):
        inside |= np.sqrt((x - cx) ** 2 + (y - cy) ** 2) < r_lesion + margin
    return torch.tensor(~inside, dtype=torch.float32)[None, None]
