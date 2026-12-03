from pathlib import Path
import elasticdeform
import itk
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from icon_registration import data as icon_data
from icon_registration.test_utils import read_copd_pointset
from PIL import Image

ROOT = Path(__file__).parent.parent.parent
DATA_DIR = ROOT / "data"
DRIVE_DIR = DATA_DIR / "drive"
DIRLAB_DIR = DATA_DIR / "dirlab"
HCP_DIR = DATA_DIR / "hcp"
OAI_DIR = DATA_DIR / "oai"
REGLIB_DIR = DATA_DIR / "reglib"
WEIGHTS_DIR = DATA_DIR / "weights"
CACHE_DIR = DATA_DIR / "cache"


def triangles(samples=2000, size=128, hollow=True, batch_size=10):
    """Triangles and Circles (Sec. 5.1). Two shuffled loaders over the same images: zip them for random pairs."""
    return icon_data.get_dataset_triangles(
        data_size=size, hollow=hollow, samples=samples, batch_size=batch_size
    )


def load_drive_masks():
    """The 20 DRIVE training vessel masks, float tensor [20, 1, 584, 565], vessels = 1."""
    paths = sorted(DRIVE_DIR.glob("labels/*.png"))
    masks = np.stack([np.array(Image.open(p)) > 0 for p in paths])
    return torch.tensor(masks, dtype=torch.float32)[:, None]


def load_drive_image(i):
    """DRIVE training fundus image i (21..40), uint8 [584, 565, 3]."""
    return np.array(Image.open(DRIVE_DIR / "images" / f"{i}.tif"))


def warp_drive_masks(warps_per_pair=20, extra_deformation=False, seed=0, invert=True):
    """Pairs (mask, elastically warped mask) at full resolution, cached in data/cache.

    Same warps as icon_registration.data.get_dataset_retina, whose DRIVE source
    (an Activeloop hub) is gone.
    """
    cache = CACHE_DIR / f"drive_{warps_per_pair}_{extra_deformation}_{seed}{'_inv' if invert else ''}.pt"
    if cache.exists():
        return torch.load(cache)
    np.random.seed(seed)
    masks = load_drive_masks()
    if invert:  # the authors' get_dataset_retina: manual_mask * -1 + 1, i.e. vessels 0 on a background of 1
        masks = 1 - masks
    warped = []
    for _ in range(warps_per_pair):
        for mask in masks[:, 0].numpy():
            if extra_deformation:
                mask = elasticdeform.deform_random_grid(mask, sigma=60, points=3)
            mask = elasticdeform.deform_random_grid(mask, sigma=25, points=3)
            mask = elasticdeform.deform_random_grid(mask, sigma=12, points=6)
            warped.append(torch.tensor(mask)[None])
    pairs = masks.repeat(warps_per_pair, 1, 1, 1), torch.stack(warped)
    CACHE_DIR.mkdir(exist_ok=True)
    torch.save(pairs, cache)
    return pairs


def drive(warps_per_pair=20, downsample_factor=2, blur_sigma=1, extra_deformation=False, batch_size=10, invert=True,
          shuffle_seed=0):
    """DRIVE registration pairs (Sec. 5.1): 400 pairs of 292x282. Defaults = the authors' Fig. 3/4 notebook
    (training_scripts/cvpr_clean/ablations/Registration_convergence_elbow_plots_retina.ipynb): get_dataset_retina(
    extra_deformation=False, downsample_factor=2, blur_sigma=1, warps_per_pair=20), inverted masks, shuffled pairs.

    Returns two loaders to zip: they shuffle with identically seeded generators, so pairs stay matched
    (shuffle_seed=None: no shuffling).
    """
    loaders = []
    for images in warp_drive_masks(warps_per_pair, extra_deformation, invert=invert):
        images = F.avg_pool2d(images, downsample_factor)
        if blur_sigma is not None:
            images = TF.gaussian_blur(images, 4 * blur_sigma + 1, blur_sigma)
        dataset = torch.utils.data.TensorDataset(images)
        generator = None if shuffle_seed is None else torch.Generator().manual_seed(shuffle_seed)
        loaders.append(torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=generator is not None,
                                                   generator=generator))
    return tuple(loaders)


def load_dirlab_copd1():
    """DirLab copd1: inspiration/expiration CT, lung masks and the 300 landmark pairs (physical coordinates, mm)."""
    def read(phase, kind):
        return itk.imread(str(DIRLAB_DIR / f"copd1_highres_{phase}_STD_COPD_{kind}.nii.gz"))

    return {
        "insp": read("INSP", "img"),
        "exp": read("EXP", "img"),
        "insp_mask": read("INSP", "label"),
        "exp_mask": read("EXP", "label"),
        "insp_points": read_copd_pointset(str(DIRLAB_DIR / "copd1_300_iBH_xyz_r1.txt")),
        "exp_points": read_copd_pointset(str(DIRLAB_DIR / "copd1_300_eBH_xyz_r1.txt")),
    }


def load_hcp_pair():
    """Two skull-stripped HCP T1w brains (subjects 2 and 8 of the ICON test data)."""
    return tuple(itk.imread(str(HCP_DIR / f"{s}_T1w_acpc_dc_restore_brain.nii.gz")) for s in (2, 8))


def oai_paths():
    """OAI knee DESS MRIs. LEFT knees must be flipped to match RIGHT ones before registering."""
    return sorted(OAI_DIR.glob("*.nii.gz"))


def load_reglib_pair():
    """The brain MRI pair from the uniGradICON README (3D Slicer sample data)."""
    return tuple(itk.imread(str(REGLIB_DIR / f"RegLib_C01_{i}.nrrd")) for i in (1, 2))
