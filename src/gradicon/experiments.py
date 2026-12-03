"""2D runs of Sec. 5.3 (Fig. 3, lambda sweep) and Sec. 5.4 (Fig. 4, convergence), saved so the notebooks just load them.

A run lives in results/runs/<name>/: config.json, history.npz (every step's loss terms), weights.pt, summary.json
(mean of the last 100 steps, as in the authors' Fig. 3 notebook: similarity = 1 - LNCC averaged over both directions,
folds = %|J|), and example.png.
"""

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from gradicon import data
from gradicon.models import REGULARIZERS, REGULARIZERS_DRIVE, RESULTS_DIR, make_net, register, save, train, use_device
from gradicon.plot import show_result

RUNS_DIR = RESULTS_DIR / "runs"

# Fig. 4 is not at lambda0: the authors picked lambda per method for matched regularity (Plot_convergence_speed.ipynb,
# index into the sweep -6..6): ICON 2^4 * lambda0 and GradICON 2^-1 * lambda0 on DRIVE, ICON 2^2 * lambda0 and GradICON 2^-3 * lambda0 on
# Triangles. The plot spans ~2,400 iterations: 12 epochs of Triangles (200 steps), 60 of DRIVE (40 steps).
FIG4_EXPONENTS = {("drive", "icon"): 4, ("drive", "gradicon"): -1, ("triangles", "icon"): 2, ("triangles", "gradicon"): -3}
FIG4_EPOCHS = {"triangles": 12, "drive": 60}


def loaders(dataset, samples=2000, batch_size=10):
    if dataset == "triangles":
        return data.triangles(samples=samples, batch_size=batch_size)
    if dataset == "drive":
        return data.drive(batch_size=batch_size)
    raise ValueError(dataset)


def lambda0(dataset, regularizer):
    return REGULARIZERS_DRIVE[regularizer] if dataset == "drive" else REGULARIZERS[regularizer][1]


def run_name(dataset, regularizer, exponent, epochs, seed):
    return f"{dataset}-{regularizer}-e{exponent:+d}-ep{epochs}-s{seed}"


def summarize(history, input_shape, last=100):
    fields = history[0]._fields
    h = np.array(history)[-last:].mean(axis=0)
    return {
        "similarity": float(h[fields.index("similarity_loss")] / 2),
        "regularizer": float(h[1]),
        "folds_percent": float(h[-1] / np.prod(input_shape[2:]) * 100),
    }


def run_2d(dataset="triangles", regularizer="gradicon", exponent=0, epochs=60, seed=0, samples=2000, force=False):
    """Train one Stage1 network with lambda = lambda0 * 2^exponent, the paper's protocol otherwise. Skips finished runs."""
    name = run_name(dataset, regularizer, exponent, epochs, seed)
    out = RUNS_DIR / name
    if (out / "summary.json").exists() and not force:
        return load_run(name)
    use_device()
    torch.manual_seed(seed)
    np.random.seed(seed)
    d1, d2 = loaders(dataset, samples=samples)
    image_A, image_B = next(iter(d1))[0], next(iter(d2))[0]
    lmbda = lambda0(dataset, regularizer) * 2.0**exponent
    net = make_net(image_A.shape, regularizer, lmbda=lmbda)
    start = time.time()
    history = train(net, d1, d2, epochs=epochs)
    seconds = time.time() - start

    out.mkdir(parents=True, exist_ok=True)
    config = dict(dataset=dataset, regularizer=regularizer, exponent=exponent, lmbda=lmbda, epochs=epochs,
                  seed=seed, samples=samples, input_shape=list(image_A.shape), seconds=seconds)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    np.savez(out / "history.npz", history=np.array(history), fields=np.array(history[0]._fields))
    save(net, out / "weights.pt")
    summary = summarize(history, image_A.shape)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    fig = show_result(register(net, image_A, image_B), image_A, image_B, title=name)
    fig.savefig(out / "example.png", dpi=80)
    plt.close(fig)
    return load_run(name)


def load_run(name):
    out = RUNS_DIR / name
    h = np.load(out / "history.npz")
    return {
        "name": name,
        "config": json.loads((out / "config.json").read_text()),
        "summary": json.loads((out / "summary.json").read_text()),
        "history": h["history"],
        "fields": list(h["fields"]),
        "weights": out / "weights.pt",
    }


def all_runs(pattern="*"):
    """Every finished run matching a glob on the name, e.g. all_runs("triangles-*-ep60-*")."""
    return [load_run(p.name) for p in sorted(RUNS_DIR.glob(pattern)) if (p / "summary.json").exists()]


def load_net(run):
    """The trained network of a run (from load_run), in eval mode."""
    from gradicon.models import load

    c = run["config"]
    return load(run["weights"], c["input_shape"], c["regularizer"], c["lmbda"])
