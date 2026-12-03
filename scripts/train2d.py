"""Train 2D registration networks (Sec. 5.3 and 5.4) and save each run in results/runs/ (see gradicon/experiments.py).

    uv run scripts/train2d.py                                     # one GradICON run on Triangles and Circles, 60 epochs
    uv run scripts/train2d.py --fig4                              # Fig. 4 as the authors ran it (lambda per method), ~1 h
    uv run scripts/train2d.py --reg bending diffusion icon gradicon --exp -4 -2 0 2 4 --epochs 10   # Fig. 3, coarse
    uv run scripts/train2d.py --dataset drive --reg gradicon --epochs 60

Cost on the Mac (MPS): ~30 s per epoch at 2000 Triangles and Circles, ~25 s per epoch on DRIVE (400 pairs).
The paper's full Fig. 3 is 4 regularizers x 13 lambda x 60 epochs, about 26 hours: subsample --exp.
Finished runs are skipped, so the script can be rerun after an interruption; --force retrains.
"""

import argparse

from gradicon.experiments import FIG4_EPOCHS, FIG4_EXPONENTS, run_2d

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", default="triangles", choices=["triangles", "drive"])
parser.add_argument("--reg", nargs="+", default=["gradicon"], choices=["bending", "diffusion", "icon", "gradicon", "svf"])
parser.add_argument("--exp", nargs="+", type=int, default=[0], help="lambda = lambda0 * 2^exp, the paper uses -6..6")
parser.add_argument("--epochs", type=int, default=60)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--samples", type=int, default=2000)
parser.add_argument("--force", action="store_true")
parser.add_argument("--fig4", action="store_true", help="the four Fig. 4 runs, with the authors' lambda and length")
args = parser.parse_args()

jobs = [(args.dataset, r, e, args.epochs) for r in args.reg for e in args.exp]
if args.fig4:
    jobs = [(d, r, e, FIG4_EPOCHS[d]) for (d, r), e in FIG4_EXPONENTS.items()]
for dataset, regularizer, exponent, epochs in jobs:
    run = run_2d(dataset, regularizer, exponent, epochs, args.seed, args.samples, args.force)
    s = run["summary"]
    print(f"{run['name']:45s} similarity {s['similarity']:.4f}  folds {s['folds_percent']:.4f}%  "
          f"({run['config']['seconds'] / 60:.1f} min)", flush=True)
