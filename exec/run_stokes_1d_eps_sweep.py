"""Sweep epsilon for 1D HOS Stokes-wave propagation error.

For each (case, hos_order, epsilon) triple this runs the 1D HOS solver
initialized from a 2nd-order Stokes wave, then compares the simulated
free-surface history against the analytical Stokes solution and reduces
the result to two scalars normalized by amplitude:

    mean_err = mean_{t > 0, x}  |eta_sim - eta_an| / a
    max_err  =  max_{t > 0, x}  |eta_sim - eta_an| / a

epsilon is swept over 0, 0.1, ..., 1.0 (11 values).  hos_order is in
{2, 3}.  Two distinct Stokes initial conditions (different ka/kh) give
the four (case, order) curves drawn in exec/viz_stokes_1d_eps_sweep.py.

Output: exps/stokes-1d/data/eps_sweep.npz containing
    eps         (Neps,)
    orders      (Norders,)        [2, 3]
    case_names  (Ncases,)         string labels e.g. "ka=0.08, kh=1.0"
    case_meta   (Ncases,) object  per-case dict with full params
    mean_err    (Ncases, Norders, Neps)
    max_err     (Ncases, Norders, Neps)

Visualization is in exec/viz_stokes_1d_eps_sweep.py -- this script does
NOT produce figures.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from sim.nonlinear_wave_solver_1d import (
    NonlinearWave1DSolver,
    stokes2_analytical,
)


# Two Stokes initial conditions (different ka, kh).  Single wavelength
# (m = 2 on L = 2*pi gives k = 1) keeps the analysis clean.
#   name,                m, ka,   kh,   periods, n_frames, spf
CASES = [
    ("ka=0.08, kh=1.0",  2, 0.08, 1.0,  10.0,    60,       20),
    ("ka=0.20, kh=2.0",  2, 0.20, 2.0,  10.0,    60,       20),
]
ORDERS = [2, 3]
EPS_LIST = np.round(np.linspace(0.0, 1.0, 11), 3)


def run_one(
    *,
    N: int, L: float, depth: float, g: float,
    amplitude: float, m: int,
    n_frames: int, periods: float, spf: int,
    eps: float, order: int,
) -> tuple[float, float]:
    """Run one (eps, order) sim and return (mean_err, max_err) vs analytical."""
    k = m * np.pi / L
    omega_lin = np.sqrt(g * k * np.tanh(k * depth))
    T_lin = 2.0 * np.pi / omega_lin
    total_t = periods * T_lin
    frame_dt = total_t / n_frames

    sol = NonlinearWave1DSolver(
        res=N, dx=L / N, depth=depth, g=g,
        epsilon=eps, hos_order=order, use_paper_lowpass=True,
    )
    sol.init_stokes(amplitude=amplitude, wave_number=m)

    dt = frame_dt / spf
    x = (np.arange(N) + 0.5) * (L / N)

    err_max = 0.0
    err_sum = 0.0
    err_count = 0

    for f in range(1, n_frames + 1):
        for _ in range(spf):
            sol.step(dt)
        ti = f * frame_dt
        eta_an = stokes2_analytical(
            x, ti, amplitude, k, depth, g=g, use_stokes3_freq=True
        )
        diff = np.abs(sol._height - eta_an) / amplitude
        err_max = max(err_max, float(diff.max()))
        err_sum += float(diff.sum())
        err_count += diff.size

    return err_sum / err_count, err_max


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="exps/stokes-1d/data")
    ap.add_argument("--N", type=int, default=256)
    args = ap.parse_args()

    L = 2.0 * np.pi
    g = 1.0

    Nc = len(CASES)
    No = len(ORDERS)
    Ne = len(EPS_LIST)
    mean_err = np.full((Nc, No, Ne), np.nan)
    max_err = np.full((Nc, No, Ne), np.nan)

    case_names = [c[0] for c in CASES]
    case_meta = []

    t_global = time.time()
    for ci, (name, m, ka, kh, periods, n_frames, spf) in enumerate(CASES):
        k = m * np.pi / L
        amplitude = ka / k
        depth = kh / k
        case_meta.append({
            "name": name, "m": m, "ka": ka, "kh": kh,
            "amplitude": amplitude, "depth": depth,
            "periods": periods, "n_frames": n_frames, "spf": spf,
            "L": L, "g": g, "N": args.N,
        })
        print(f"[eps_sweep] case '{name}': "
              f"m={m}, ka={ka}, kh={kh}, a={amplitude:.4f}, h={depth:.4f}")
        for oi, order in enumerate(ORDERS):
            for ei, eps in enumerate(EPS_LIST):
                t0 = time.time()
                me, xe = run_one(
                    N=args.N, L=L, depth=depth, g=g,
                    amplitude=amplitude, m=m,
                    n_frames=n_frames, periods=periods, spf=spf,
                    eps=float(eps), order=int(order),
                )
                mean_err[ci, oi, ei] = me
                max_err[ci, oi, ei] = xe
                print(f"  order={order} eps={eps:.2f}: "
                      f"mean={me:.3e}, max={xe:.3e}  "
                      f"({time.time() - t0:.2f}s)")

    print(f"[eps_sweep] total elapsed: {time.time() - t_global:.1f}s")

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "eps_sweep.npz")
    np.savez(
        out_path,
        eps=np.asarray(EPS_LIST),
        orders=np.asarray(ORDERS),
        case_names=np.asarray(case_names),
        case_meta=np.asarray(case_meta, dtype=object),
        mean_err=mean_err,
        max_err=max_err,
    )
    print(f"[eps_sweep] saved -> {out_path}")


if __name__ == "__main__":
    main()
