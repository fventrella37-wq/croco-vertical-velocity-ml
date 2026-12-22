# croco-vertical-velocity-ml

Python code, trained models and results for predicting the vertical ocean velocity $w$ from
the near-surface horizontal velocity $(u, v)$ in the output of the CROCO ocean model.

The vertical velocity at 16 fixed depths between −11.2 and −116.6 m is predicted from a
$7\times7$ stencil of $(u, v)$ at −11.2 m with two models:

- a per-level linear regression (one fit for each target depth);
- a convolutional neural network conditioned on depth through Feature-wise Linear Modulation
  (FiLM), in PyTorch.

The models are trained on one region of the Alb500 CROCO simulation of the western
Mediterranean and evaluated on two other regions.

## Repository structure

| Path | Content |
|---|---|
| `notebook_nuredduna.ipynb` | Main workflow: reading the CROCO output with xcroco, interpolation onto fixed z-levels, region selection, 3D divergence, vertical correlation of $w$, per-level linear regression, FiLM network |
| `notebook_nuredduna_seeds.ipynb` | Training of an ensemble of 274 FiLM networks with different random seeds; ensemble statistics |
| `notebook_nuredduna_noise.ipynb` | Sensitivity of both models to white Gaussian noise added to the input velocities |
| `notebook_nuredduna_temporal.ipynb` | Evaluation of the models on other snapshots of the simulation and training on summer snapshots |
| `fig_*.py`, `prep.py`, `prep2.py`, `predict.py`, `runcells_agu.py`, `sm_temporal_figures.py`, `agu_style.py`, `paths.py` | Plotting scripts |
| `cnn_seeds_film/` | Trained FiLM networks, one folder per seed: `config.json`, `model_final.pt` (PyTorch `state_dict`), `history.csv`, `result.json`, validation $R^2$ (`*_r2.csv`); ensemble summaries (`ensemble_*.csv`, `lr_reference.*`); `noise_algerian/` (noise experiment) |
| `lr_perlevel_run_20261008_174912/` | Per-level linear regression: fitted model (`.pkl`, scikit-learn) and out-of-sample $R^2$ at the 16 target levels |
| `temporal_validation/`, `temporal_validation_summer_2136/`, `temporal_validation_summer_2360/` | Results of the evaluation on other snapshots (CSV) |
| `cnn_summer_film_2136/`, `cnn_summer_film_2360/` | FiLM networks trained on the snapshots of 7 August and 4 September 2011 |

The notebooks are distributed without their outputs. The result folders (`cnn_seeds_film/`,
`lr_perlevel_run_20261008_174912/`, `temporal_validation*/`, `cnn_summer_film_*/`) are distributed
as zip archives with the same names: extract them in the repository root before use (see Installation).

### Region names

| Name in code and files | Region |
|---|---|
| `Ibiza` (`IB`; `Train` in the temporal notebook) | South-West Mediterranean (training) |
| `Alboran` (`NA`) | Alboran Sea (evaluation) |
| `Algerian` (`AG`; `Transition` in the temporal notebook) | transition region between the Alboran Sea and the open western Mediterranean (evaluation) |

## Input data

The code reads the output of the Alb500 CROCO simulation (500 m horizontal resolution,
70 σ levels, 3-hourly averages) of Capó et al. (2021). The files used here are archived on
Zenodo (https://doi.org/10.5281/zenodo.25524262, CC BY 4.0):

- `grd_alb500sm.nc`: model grid;
- `croco_avg.0656.nc`: training snapshot (time index 0, 3 February 2011, 19:30 UTC);
- `croco_avg.2136.nc`, `croco_avg.2360.nc`: summer training snapshots (time index 0,
  7 August and 4 September 2011, 19:30 UTC).

Put them in the repository root (they are ignored by git). The evaluation over the
year uses 57 more weekly snapshots (January 2011 to February 2012, some 350 GB), which are
not distributed because of their size; their results are included in `temporal_validation*/`.

Capó, E., McWilliams, J. C., Mason, E., & Orfila, A. (2021). Intermittent frontogenesis in the
Alboran Sea. *Journal of Physical Oceanography*, 51(5), 1417–1439.
https://doi.org/10.1175/JPO-D-20-0277.1

## Installation

```bash
git clone https://github.com/fventrella37-wq/croco-vertical-velocity-ml.git
cd croco-vertical-velocity-ml
for f in *.zip; do unzip -q "$f"; done   # extracts the result folders
pip install -r requirements.txt
```

`xcroco` is part of the CROCO python tools **croco_pytools v2.0.4**, distributed by the CROCO
project and not on PyPI: unpack it as `croco_pytools-v2.0.4/` in the repository root (the
notebooks add `./croco_pytools-v2.0.4/xcroco` to the Python path). Its dependencies are listed
in `croco_pytools-v2.0.4/env.yml`.

## Usage

Run the notebooks from the repository root, in this order:

1. `notebook_nuredduna.ipynb` (writes `derivate_oceaniche.npz`, the fitted linear regression
   and a single FiLM network);
2. `notebook_nuredduna_seeds.ipynb`: run as it is, it reads the 274 trained networks in
   `cnn_seeds_film/` and draws the validation maps of the representative network (seed 261).
   The cells of the per-level linear regression (Section 9), of the ensemble training
   (`run_seed()` and the loop over the seeds, which write `cnn_seeds_film/`) and of the
   ensemble statistics (Section 12) are raw cells, which Jupyter does not run: convert them
   to code cells to retrain the networks (about 0.35 h per seed on our server);
3. `notebook_nuredduna_noise.ipynb` (writes `cnn_seeds_film/noise_algerian/`);
4. `notebook_nuredduna_temporal.ipynb` (writes `temporal_validation*/` and `cnn_summer_film_*/`).
   The evaluation at the weekly snapshots reads 57 raw CROCO files of about 6 GB each
   (some 350 GB in total), too large to be distributed: the two cells that read them (Sections 5
   and 6) are raw cells, which Jupyter does not run, and their results are included in
   `temporal_validation/`. The other cells run with the distributed files: they check the
   models at the training snapshot and build the tables and figures from the included results.
   To recompute the evaluation from the raw files, convert the two cells to code cells, set
   `RAW_DIR` (`RAW_DIR_S` in Section 7) to the folder of the raw files and `FILE_EVERY`
   (`FILE_EVERY_S`) to 1 if the folder contains only the weekly files; the value 7 is for a
   folder with one file per day, as on our server.

The trained networks and the results of steps 2–4 are already included. Steps 3 and 4 skip
whatever is already in the result folders, including the training on the summer snapshots:
to recompute it, move the included folders elsewhere first.

### Plotting scripts

The plotting scripts are run from the repository root (e.g. `python fig_training_agu.py`). They
read the CROCO files and the result folders from the repository root, write the figures to
`figures_out/` and intermediate files to `cache/`. The three folders can be changed
with the environment variables `VV_WORKDIR`, `VV_FIGDIR` and `VV_CACHE` (see `paths.py`).

| Script | Output | Needs |
|---|---|---|
| `fig_zlevels_domains.py` | fixed z-levels and map of the three regions | grid, `croco_avg.0656.nc` |
| `fig_arch_agu.py out.svg out.pdf` | diagram of the FiLM network | TeX Gyre Heros and Latin Modern Math fonts (paths at the top of the script), `cairosvg` |
| `fig_divergence.py` | probability density function of the 3D divergence | `derivate_oceaniche.npz` (written by `notebook_nuredduna.ipynb`) |
| `prep2.py`, then `MAT_H=7.8 python runcells_agu.py matrix 0.355`, `runcells_agu.py corr 0.89`, `runcells_agu.py lrcoef 0.72` | correlation matrix of $w$, correlation with the reference level, regression coefficients | `croco_avg.0656.nc`, grid, `notebook_nuredduna.ipynb` |
| `prep.py`, `predict.py`, then `fig_val_maps_agu.py <LR\|FiLM>` | maps of predicted and CROCO $w$ on the two evaluation regions (`predict.py` is needed only for `FiLM`) | `croco_avg.0656.nc`, grid, `cnn_seeds_film/` |
| `fig_training_agu.py` | training loss and $R^2$ of the ensemble during training | `cnn_seeds_film/` |
| `sm_temporal_figures.py` | $R^2$, boundary layer and vertical correlation of $w$ over the year | `temporal_validation*/`, grid, `croco_avg.0656.nc` |

`runcells_agu.py` runs the plotting cells of `notebook_nuredduna.ipynb`; its second argument
scales the figure size so that the printed width equals the width of the figure in the paper,
with all text at 8 pt (0.355, 0.89 and 0.72 for the three figures), and the environment variable
`MAT_H` sets the height of the correlation-matrix figure; `agu_style.py` sets the common plotting
style.

### Loading a trained network

`model_final.pt` is a PyTorch `state_dict`. The network class is defined in Section 10 of
`notebook_nuredduna.ipynb` and the parameters of each run are in its `config.json`. Inputs
and targets are standardized with statistics of the training region (computed in the notebook).

## License

The code is released under the MIT License (see `LICENSE`).
