# Chaotic Photon Scattering in a Binary Black-Hole Spacetime

This repository contains a computational nonlinear dynamics project studying photon scattering in a simplified binary black-hole spacetime.

The project numerically evolves photon trajectories, classifies their final outcomes, and visualizes how small changes in initial conditions can lead to different fates. The main goal is to explore chaotic-scattering-like behavior using trajectory plots, fate maps, dwell-time plots, and numerical diagnostics.

## Project overview

The simulation models a fixed two-center black-hole spacetime and follows photons moving in the symmetry plane of the system. Each photon is launched from a chosen starting position with a chosen direction. The code then integrates the trajectory until the photon is captured by one of the black holes, escapes through an outer boundary, or reaches the maximum allowed integration time.

The project focuses on questions such as:

* Which black hole captures a photon?
* Does the photon escape?
* How long does the photon remain near the binary before deciding its final fate?
* Do nearby initial conditions produce very different outcomes?

The strongest results come from zoomed scans of initial conditions where all three outcomes appear in a very small interval. These scans support the interpretation that the system exhibits sensitive dependence on initial conditions, which is a key feature of chaotic scattering.

## Repository structure

```text
.
├── binary-bh.ipynb
├── src
│   ├── params.py
│   ├── metric.py
│   ├── geodesics.py
│   ├── initial_conditions.py
│   ├── integrate.py
│   ├── classify.py
│   ├── scans.py
│   └── plotting.py
└── Report
    ├── final_report.tex
    └── figures
        ├── single_photon_trajectory.png
        ├── single_photon_distance_from_bh.png
        ├── normalized_hamiltonian_plot.png
        ├── fate_map_start.png
        ├── dwell_time_start.png
        ├── multi_photon_trajectories_start.png
        ├── fate_map_zoom.png
        ├── dwell_time_zoom.png
        ├── multi_photon_trajectories_zoom.png
        ├── fate_map_ultra_zoom.pdf
        ├── dwell_time_ultra_zoom.pdf
        └── multi_photon_bundle_ultra_zoom.pdf
```

## Main files

### `binary-bh.ipynb`

Main working notebook for running simulations, generating scans, plotting results, and testing regions of interest.

### `src/params.py`

Defines the physical and numerical parameters used by the simulation.

### `src/metric.py`

Contains geometry-related helper functions, including distances to each black hole, the spacetime potential, and Hamiltonian diagnostic calculations.

### `src/geodesics.py`

Defines the system of differential equations used to evolve photon trajectories.

### `src/initial_conditions.py`

Creates valid photon initial conditions from a starting position and launch direction.

### `src/integrate.py`

Handles numerical integration of individual photon trajectories and stops the integration when a photon is captured or escapes.

### `src/classify.py`

Classifies the result of an integrated trajectory and computes dwell time.

### `src/scans.py`

Runs scans over neighboring initial conditions and stores the outcome, dwell time, final state, and numerical diagnostics for each photon.

### `src/plotting.py`

Contains plotting functions for single trajectories, multi-photon bundles, fate maps, dwell-time plots, distance diagnostics, and Hamiltonian-error checks.

## Final outcomes

Each photon trajectory is classified as one of the following:

* `capture_left`: captured by the left black hole
* `capture_right`: captured by the right black hole
* `escape`: escapes through the outer boundary
* `unclassified`: reaches the maximum integration time without capture or escape
* `failed`: numerical integration failed

## Dwell time

Dwell time measures how long a photon remains in the scattering region before reaching its final outcome. Large dwell times indicate photons that stay near the binary for a long time before escaping or being captured.

Dwell-time peaks are especially important because they often occur near transitions between different final outcomes. In this project, those peaks are used as evidence of sensitive dependence on initial conditions.

## Installation

This project uses Python with NumPy, SciPy, Pandas, Matplotlib, and Jupyter.

A basic setup is:

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy scipy pandas matplotlib jupyter
```

Then open the notebook:

```bash
jupyter notebook binary-bh.ipynb
```

or open the project folder directly in VSCode.

## Running the project

The main workflow is:

1. Open `binary-bh.ipynb`.
2. Import the modules from `src/`.
3. Choose simulation parameters.
4. Run a single-photon trajectory.
5. Run scans over initial conditions.
6. Generate fate maps and dwell-time plots.
7. Save figures into `Report/figures/`.
8. Compile the final report from `Report/final_report.tex`.

## Report

The final writeup is located in:

```text
Report/final_report.tex
```

The report figures are stored in:

```text
Report/figures/
```

To compile the report, move into the `Report` directory and run:

```bash
pdflatex final_report.tex
pdflatex final_report.tex
```

## Notes

This project is a finite-screen numerical scattering experiment. Photons are launched from a chosen starting screen rather than from infinity.

The project is intended as a nonlinear dynamics study of photon scattering, fate basins, dwell time, and sensitive dependence on initial conditions.
