Plotting scripts for Figures 2-6, 8 and 12-14 of the manuscript
"Deadlocks of Learned Navigation Policies Behind a Control-Barrier-Function Safety Filter".

Both scripts read only result files in the repository https://github.com/pouyapd/SafeNav-RL
(paths are given in the figure captions). They do not train or evaluate any policy.

To run them, place this folder inside a clone of the repository as paper_draft/revision_5/figure_scripts/
and run, from that folder:
  python make_final_figures.py      (writes ../figures/)
  python make_revised_figures.py    (Figures 5, 6, 13 and 14; writes ../figures/)
Requirements: Python 3.12, NumPy, pandas, Matplotlib, PyTorch (as in the repository's pyproject.toml).

Checked on 2026-12-17: run in a clean export of the repository, both scripts reproduce the nine figure files
of the submission (Figures 2-6, 8, 12-14) byte for byte, apart from the PDF dates.

Figures 16, 17 and S3-S5 are drawn by experiments/distribution_shift/make_figures_shift.py and
Figure S2 by experiments/ppo_lagrangian_v2/compare_versions.py, both in the repository.
