"""Download the datasets and pretrained weights into data/ (see data/README.md).

    uv run scripts/download_data.py              # everything (~1.5 GB)
    uv run scripts/download_data.py drive 3d     # only some groups

Files that already exist are skipped, so the script can be rerun after a failure.
"""

import json
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

HF_DRIVE = "https://huggingface.co/datasets/Zomba/DRIVE-digital-retinal-images-for-vessel-extraction/resolve/main"
GIRDER_API = "https://data.kitware.com/api/v1"
ICON_TEST_FOLDER = "61d3a99d4acac99f429277d7"  # icon_registration/test_utils.py
ICON_RELEASES = "https://github.com/uncbiag/ICON/releases/download/pretrained_models_v1.0.0"
UNIGRADICON_RELEASES = "https://github.com/uncbiag/uniGradICON/releases/download"
SLICER_MIRROR = "https://www.hgreer.com/assets/slicer_mirror"


def download(url, dest):
    dest = Path(dest)
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"{dest.relative_to(DATA_DIR)}  <-  {url}", flush=True)
    tmp = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)


def girder_get(path):
    return json.load(urllib.request.urlopen(GIRDER_API + path))


def girder_folder(name):
    folders = girder_get(f"/folder?parentType=folder&parentId={ICON_TEST_FOLDER}&limit=0")
    return next(f["_id"] for f in folders if f["name"] == name)


def girder_items(folder_name, dest_dir, suffix=""):
    for item in girder_get(f"/item?folderId={girder_folder(folder_name)}&limit=0"):
        if item["name"].endswith(suffix):
            download(f"{GIRDER_API}/item/{item['_id']}/download", dest_dir / item["name"])


def get_drive():
    """DRIVE training set: 20 fundus images (ids 21-40) and manual vessel masks."""
    for i in range(21, 41):
        download(f"{HF_DRIVE}/train/input/{i}.tif", DATA_DIR / "drive" / "images" / f"{i}.tif")
        download(f"{HF_DRIVE}/train/label/{i}.png", DATA_DIR / "drive" / "labels" / f"{i}.png")


def get_3d():
    """Samples of the paper's 3D test sets, as used by the ICON test suite."""
    girder_items("lung_test_data", DATA_DIR / "dirlab")
    girder_items("brain_test_data", DATA_DIR / "hcp", suffix=".nii.gz")
    girder_items("knees_diverse_sizes", DATA_DIR / "oai")
    for name in ("RegLib_C01_1.nrrd", "RegLib_C01_2.nrrd"):
        download(f"{SLICER_MIRROR}/{name}", DATA_DIR / "reglib" / name)


def get_weights():
    """The paper's GradICON networks (lung, brain, knee) and uniGradICON."""
    for task in ("lung", "brain", "knee"):
        name = f"{task}_model_weights_step_2.trch"
        download(f"{ICON_RELEASES}/{name}", DATA_DIR / "weights" / name)
    download(
        f"{UNIGRADICON_RELEASES}/unigradicon_weights/Step_2_final.trch",
        DATA_DIR / "weights" / "unigradicon.trch",
    )
    download(
        f"{UNIGRADICON_RELEASES}/multigradicon_weights/Step_2_final.trch",
        DATA_DIR / "weights" / "multigradicon.trch",
    )


GROUPS = {"drive": get_drive, "3d": get_3d, "weights": get_weights}

if __name__ == "__main__":
    for group in sys.argv[1:] or GROUPS:
        GROUPS[group]()
    print("done")
