# Recovered drafts (9 Dec 2026)

Rebuilt from the Claude Code transcripts of the Mac sessions after the laptop was lost.
They go back into `local/` (gitignored) once restored; this folder exists only on this branch.

| File | Source | State |
|---|---|---|
| `report/main.tex` | the file as read on 3 Dec, 09:30 UTC (all sections merged in one file) | exact copy of that moment; later hand edits are lost |
| `report/preamble.tex` | written 3 Dec, 00:26 UTC, no later edits | exact |
| `report/refs.bib` | 6 ICON-line entries verbatim; 6 classics re-entered | check the 6; `sun2024nir` is a TODO |
| `slides/gradicon-talk.tex` | written 3 Dec, 09:32 UTC (beamer, moloch theme) | exact copy of that write |
| `PROMPTS.md` | every prompt typed in the two MIA sessions (26 Nov, 2-3 Dec) | verbatim |

Missing, to rebuild:
- the figure files:
  - report `fig/paper/fig2.pdf`, `fig/paper/fig17d.pdf`; slides `fig1`, `fig2`, `fig17d`, `fig3`, `fig4`, `tab1`,
    `tab2-dirlab`, `tab2-oai`, `tab2-hcp`: vector crops of the paper PDF
  - `fig/ours/repro-2d`, `stress-2d`, `hcp-inverted`: made by `scripts/fig_*.py`, which need the runs in `results/`.
    The notebook versions of the same plots are in `docs/notebook-figures/`.
- the two `build.sh` scripts (latexmk; nothing special).
