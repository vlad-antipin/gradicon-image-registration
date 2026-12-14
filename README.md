Study of the paper "GradICON: Approximate Diffeomorphisms via Gradient Inverse Consistency" (Tian et al., CVPR 2023).

Paper: [arXiv 2206.05897](https://arxiv.org/abs/2206.05897). Authors' code: [uncbiag/ICON](https://github.com/uncbiag/ICON)
(`icon-registration`), [uncbiag/uniGradICON](https://github.com/uncbiag/uniGradICON).

## Setup

```sh
uv sync
uv run scripts/download_data.py    # ~1.8 GB into data/
```

`elasticdeform` is built from source, so a C compiler is needed (on macOS: `xcode-select --install`).
Run on macOS (Apple M4, MPS).

Data (`scripts/download_data.py drive 3d weights`):
- `drive`: DRIVE training masks, from a [Hugging Face mirror](https://huggingface.co/datasets/Zomba/DRIVE-digital-retinal-images-for-vessel-extraction)
- `3d`: DirLab COPD case 1, two HCP brains, six OAI knees, from the ICON test data on
  [data.kitware.com](https://data.kitware.com/#folder/61d3a99d4acac99f429277d7)
- `weights`: the released GradICON networks (lung, brain, knee), uniGradICON, multiGradICON

The COPDGene, HCP and OAI training sets are access-restricted; the 3D networks are not retrained here.

## Runs

In this order; outputs go to `results/`. Times on an Apple M4.

```sh
uv run scripts/train2d.py --fig4                       # Fig. 4, four runs, ~1 h
uv run scripts/train2d.py --reg bending diffusion icon gradicon svf --exp -4 -2 0 2 4 --epochs 10   # Fig. 3, ~1.5 h
uv run scripts/train2d.py --reg gradicon --epochs 20   # network used for the 2D examples, ~10 min
uv run scripts/eval3d.py                               # 3D networks on DirLab copd1, HCP, OAI, ~25 min
```

Then `notebooks/reproduction.ipynb`, and the report figures:

```sh
uv run scripts/fig_repro2d.py      # Fig. 3 and Fig. 4
uv run scripts/fig_stress.py       # 2D pairs outside the model (--recompute to register again)
uv run scripts/fig_inverted3d.py   # HCP with inverted contrast, uniGradICON and multiGradICON
```

## Layout

- `src/gradicon/`: data loaders, networks and training (`models`, `experiments`), metrics (Jacobian determinant, %|J|, inverse
  consistency, mTRE, Dice), 3D registration (`volumes`), test pairs (`toys`, `edits`), plots
- `scripts/`: the commands above
- `notebooks/reproduction.ipynb`: the results, with outputs

Differences from the paper: Fig. 3 on 5 values of lambda and 10 epochs instead of 13 values and 60 epochs; DRIVE pairs
rebuilt from the original masks with the authors' warp code; 3D results on one DirLab pair and unlabelled HCP and
OAI samples.
