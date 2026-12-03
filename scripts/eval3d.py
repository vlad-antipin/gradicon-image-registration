"""Evaluate the pretrained networks on the local 3D samples; writes results/eval3d.json and results/figs/eval3d-*.png.

    uv run scripts/eval3d.py                  # everything below (~10 min on MPS)
    uv run scripts/eval3d.py dirlab           # only some groups: dirlab, hcp, oai

dirlab  copd1: the paper's lung network with and without instance optimization (50 steps), and uniGradICON.
        mTRE on the 300 landmarks. Paper (Tab. 2, mean of 10 pairs): 1.93 mm, 1.31 mm with instance optimization.
hcp     two brains: the paper's brain network and uniGradICON. No segmentations here, so no Dice: similarity,
        folds and log-Jacobian only.
oai     two right knees: the paper's knee network and uniGradICON. Same measures.
"""

import json
import sys

import matplotlib.pyplot as plt

from gradicon.models import RESULTS_DIR, use_device
from gradicon.volumes import MODELS, evaluate_dirlab, hcp_pair, oai_pair, register_volumes, show_volumes

FIGS = RESULTS_DIR / "figs"
OUT = RESULTS_DIR / "eval3d.json"
KEEP = ("similarity_loss", "seconds", "folds_percent", "mean_log_det", "std_log_det",
        "mtre_initial", "mtre_exp_to_insp", "mtre_insp_to_exp")


def record(results, key, A, B, r, title):
    results[key] = {k: r[k] for k in KEEP if k in r}
    print(key, json.dumps(results[key]), flush=True)
    fig = show_volumes(A, B, r, title=title)
    fig.savefig(FIGS / f"eval3d-{key}.png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    OUT.write_text(json.dumps(results, indent=2))


def dirlab(results):
    lung = MODELS["lung"]()
    for steps in (None, 50):
        A, B, r = evaluate_dirlab(lung, "lung", finetune_steps=steps)
        record(results, f"dirlab-lung{'-io50' if steps else ''}", A, B, r, f"DirLab copd1, GradICON lung, IO={steps}")
    A, B, r = evaluate_dirlab(MODELS["unigradicon"](), "unigradicon")
    record(results, "dirlab-unigradicon", A, B, r, "DirLab copd1, uniGradICON")


def hcp(results):
    for name, model in (("brain", "brain"), ("unigradicon", "unigradicon")):
        A, B = hcp_pair(model)
        record(results, f"hcp-{name}", A, B, register_volumes(MODELS[model](), A, B), f"HCP, {name}")


def oai(results):
    A, B = oai_pair(0, 1)
    for name in ("knee", "unigradicon"):
        record(results, f"oai-{name}", A, B, register_volumes(MODELS[name](), A, B), f"OAI, {name}")


GROUPS = {"dirlab": dirlab, "hcp": hcp, "oai": oai}

if __name__ == "__main__":
    use_device()
    FIGS.mkdir(parents=True, exist_ok=True)
    results = json.loads(OUT.read_text()) if OUT.exists() else {}
    for group in sys.argv[1:] or GROUPS:
        GROUPS[group](results)
