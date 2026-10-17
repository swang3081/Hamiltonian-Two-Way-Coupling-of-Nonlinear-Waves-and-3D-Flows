# [TOG (SIGGRAPH Asia 2026)] Hamiltonian Two-Way Coupling of Nonlinear Waves and 3D Flows

**Sinan Wang**\*, **Ruicheng Wang**\*, **Taiyuan Zhang**, **Fan Feng**, **Jinjin He**, **Yuchen Sun**, **Zhiqi Li**, and **Bo Zhu** (\*: co-first author)

*ACM Transactions on Graphics (To appear, SIGGRAPH Asia 2026)*

[**Project Website**](https://hamwave.sinanw.com/) | [**Paper**](https://arxiv.org/pdf/2608.25203) | [**Video**](https://youtu.be/4OmikmRc6VI)

![Teaser](images/teaser.png)

This repository contains the reference implementation of the paper: a Hamiltonian framework that two-way couples a nonlinear spectral wave solver (high-order spectral / Zakharov formulation) with a 3D incompressible free-surface flow solver, enabling large-scale nonlinear ocean waves to interact with local 3D dynamics such as rigid bodies and splashes.

## Requirements

- Windows or Linux with an NVIDIA GPU (CUDA)
- Python 3.10+

```bash
pip install -r requirements.txt
```

### AMGPCG_Pybind (pressure solver)

The 3D fluid solver uses [AMGPCG_Pybind](https://github.com/wrc042/AMGPCG_Pybind), an AMG-preconditioned CG solver with Warp bindings:

```bash
git clone https://github.com/wrc042/AMGPCG_Pybind.git
cd AMGPCG_Pybind
pip install --no-build-isolation .
```

## Repository Layout

```
sim/        Solver library
            - nonlinear_wave_solver.py      Nonlinear spectral (HOS) wave solver
            - nonlinear_couple_solver.py    Hamiltonian two-way wave-flow coupling (our method)
            - fluid_solver.py, proj3dv1.py  3D incompressible free-surface flow (FLIP + AMGPCG projection)
            - rigid_body.py, mesh.py        Two-way coupled rigid bodies
            - couple_solver.py              Linear-wave coupling (epsilon = 0 baseline)
exec/       Demo scenes, ablations, and validation scripts
assets/     Meshes and cached SDFs used by the demos
scripts/    Utilities
```

## Running the Demos

All scripts are run from the repository root. Outputs (meshes, volumes, logs) are written to `exps/<experiment-name>/`.

### Main scenes (our method)

```bash
python exec/demo_balldrop_couple_nonlinear.py --relaxation --epsilon 0.8      # Crown Splash
python exec/demo_single_boat_couple_nonlinear.py --relaxation --epsilon 1.0   # Single Boat
python exec/demo_two_boat_couple_nonlinear.py --relaxation --epsilon 1.0      # Two Chasing Boats
python exec/demo_battleship_couple_nonlinear.py --relaxation --epsilon 0.2    # Battleship
python exec/demo_submarine_couple_nonlinear.py --relaxation --epsilon 0.3     # Submarine
python exec/demo_seaplane_couple.py --relaxation --epsilon 1.0                # Seaplane
python exec/demo_pool_nonlinear.py --relaxation --epsilon 0.2                 # Pond
python exec/demo_wave_nonlinear.py
```

Common options: `-c <case>` selects the resolution/configuration case defined at the top of each script, `--epsilon <0..1>` scales the wave nonlinearity (0 = linear), `--relaxation` enables the coupling relaxation zone (`--sigma_max` sets its strength). The `--epsilon` values above are the per-scene settings used in the paper (also the scripts' defaults).

### Ablations and baselines

```bash
python exec/demo_balldrop_couple.py        # linear-wave coupling
python exec/demo_balldrop_flip.py          # pure FLIP
python exec/demo_ablation.py               # coupling ablation
```

### Validation

```bash
# Dispersion tests (nonlinear / linear / 3D grid reference)
python exec/demo_dispersion_nonlinear.py
python exec/demo_dispersion_couple.py
python exec/grid3d.py
python exec/calibrate_dispersion.py        # dispersion calibration sweep

# Froude-number wake test
python exec/demo_frnum_nonlinear.py

# 1D Stokes-wave accuracy (linear vs HOS vs analytical)
python exec/run_stokes_1d_combined.py
python exec/viz_stokes_1d_combined_4line.py

# Nonlinearity (epsilon) sweep
python exec/run_stokes_1d_eps_sweep.py
python exec/viz_stokes_1d_eps_sweep.py

# HOS convergence study
python exec/hos_convergence_test.py
python exec/plot_hos_convergence.py
```

## Citation

```bibtex
@article{wang2026hamiltonian,
title={Hamiltonian Two-Way Coupling of Nonlinear Waves and 3D Flows},
author={Wang, Sinan and Wang, Ruicheng and Zhang, Taiyuan and Feng, Fan and He, Jinjin and Sun, Yuchen and Li, Zhiqi and Zhu, Bo},
journal={ACM Transactions on Graphics (TOG)},
volume={45},
number={6},
pages={1--20},
year={2026},
publisher={ACM New York, NY, USA},
doi={10.1145/3842540}
}
```
