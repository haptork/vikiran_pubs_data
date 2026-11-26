# Data and code: robust microstructural signatures of radiation damage in tungsten

Supporting data and scripts for U. Bhardwaj, V. Mehra, M. Warrier, "Robust Microstructural
Signatures of Radiation Damage in Tungsten Across PKA Energies and Interatomic Potentials"
(submitted to Computational Materials Science).

Successive-cascade MD of tungsten: DND-BN (EAM) and SNAP (ML) potentials at 20 and 50 keV PKA
energy, five runs per case, up to ~0.2 dpa (2 million atoms). Frames were analysed with the
SaVi/Csaransh pipeline: https://github.com/haptork/csaransh

## data/
- `case_means/<case>.csv` - case means and standard deviations over runs vs dose: total and
  boundary defects (`n_defects`, `n_boundary`, divide by 2e6 for per-atom), cluster counts,
  loop densities (TEM-visible), loop diameters. Figs. 3-5.
- `loops/<case>.csv` - per-loop records (diameter, Burgers vector, habit, run, dose). Fig. 3b,c.
- `loop_mobility/<case>.csv` - mobility classes of 1/2<111> loops per run and dose. Fig. 3d.
- `hardening/` - loop-weighted barrier analysis (per frame, per run, case summaries,
  bootstrap). Fig. 6.
- `potentials/defect_properties.csv` - defect energetics vs DFT used in Fig. 1 (Sec. 2.2);
  raw RHEA NEP output in the JSON files.
- `experiment/tgs_reza2020.csv` - TGS-inferred equivalent point-defect concentrations,
  digitised from Reza et al. 2020, as plotted in Fig. 4a.

## scripts/
Figure scripts as used for the manuscript (Python 3, numpy, pandas, matplotlib).
`plot_dpa_4cond.py`, `make_paper_figs.py`, `make_spread_fig.py` and `submission_figures.py`
build Figs. 3-6 from the case data; `publication_analysis.py` produces `hardening/`;
`fig_potential_tradeoffs.py` makes the potential comparison figure and
`graphical_abstract.py` the graphical abstract. Input paths at the top of each script point to
the authors' working directories and need to be set to `data/`.

Raw MD frames are available from the corresponding author on request.

Code: MIT licence. Data: CC BY 4.0.
