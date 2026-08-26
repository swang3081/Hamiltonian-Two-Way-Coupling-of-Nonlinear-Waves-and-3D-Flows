"""Run two Stokes-wave regimes with the 1D Zakharov solver and save raw data.

Produces two .npz files under exps/stokes-1d/data/:

    case_steep.npz   -- ka = 0.35, kh = 2.0, 12 linear periods
                        Steep regime, 5 wavelengths.  Used for the waterfall.
    case_mild.npz    -- ka = 0.065, kh = 1.0, 18 linear periods
                        Mild regime, single wave, long-time phase drift case.

Each .npz contains:
    t          (n_frames+1,)        time samples
    x          (N,)                  grid points
    eta_lin    (n_frames+1, N)       linear (eps=0) free surface history
    eta_nl     (n_frames+1, N)       nonlinear HOS-3 (eps=1) history
    eta_an     (n_frames+1, N)       analytical 2nd-order Stokes (Stokes-3 freq)
    k, omega_lin, T_lin              linear dispersion scalars
    amplitude, depth, periods, L     case parameters

Visualization is in exec/viz_stokes_1d_combined.py -- this script does NOT
produce any figures.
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


def run_case(
    name: str,
    *,
    N: int,
    L: float,
    depth: float,
    g: float,
    amplitude: float,
    wave_number_m: int,
    n_frames: int,
    periods: float,
    steps_per_frame: int,
    out_dir: str,
    eps_nl: float = 1.0,
) -> str:
    """Run one (linear + nonlinear + analytical) case and save to .npz."""
    k = wave_number_m * np.pi / L
    omega_lin = np.sqrt(g * k * np.tanh(k * depth))
    T_lin = 2.0 * np.pi / omega_lin
    total_t = periods * T_lin
    frame_dt = total_t / n_frames
    ka = k * amplitude
    kh = k * depth

    print(f"[run_stokes_1d] case '{name}': "
          f"N={N}, L={L:.4f}, k={k:.4f}, a={amplitude}, "
          f"ka={ka:.4f}, kh={kh:.4f}, periods={periods}")

    def _go(eps: float) -> np.ndarray:
        sol = NonlinearWave1DSolver(
            res=N, dx=L / N, depth=depth, g=g,
            epsilon=eps, hos_order=3, use_paper_lowpass=True,
        )
        sol.init_stokes(amplitude=amplitude, wave_number=wave_number_m)
        dt = frame_dt / steps_per_frame
        hist = np.zeros((n_frames + 1, N), dtype=np.float64)
        hist[0] = sol._height.copy()
        for f in range(1, n_frames + 1):
            for _ in range(steps_per_frame):
                sol.step(dt)
            hist[f] = sol._height.copy()
        return hist

    t0 = time.time()
    eta_lin = _go(0.0)
    print(f"               linear     done in {time.time() - t0:.2f}s")
    t0 = time.time()
    eta_nl = _go(eps_nl)
    print(f"               nonlinear (eps={eps_nl:g}) done in {time.time() - t0:.2f}s")

    x = (np.arange(N) + 0.5) * (L / N)
    t = np.arange(n_frames + 1) * frame_dt
    eta_an = np.array([
        stokes2_analytical(x, ti, amplitude, k, depth, g=g, use_stokes3_freq=True)
        for ti in t
    ])

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"case_{name}.npz")
    np.savez(
        out_path,
        t=t, x=x,
        eta_lin=eta_lin, eta_nl=eta_nl, eta_an=eta_an,
        k=np.asarray(k), omega_lin=np.asarray(omega_lin),
        T_lin=np.asarray(T_lin),
        amplitude=np.asarray(amplitude), depth=np.asarray(depth),
        periods=np.asarray(periods), L=np.asarray(L),
        wave_number_m=np.asarray(wave_number_m),
        N=np.asarray(N), g=np.asarray(g),
    )
    print(f"               saved -> {out_path}")

    # Brief sanity numbers (no plotting, just stdout)
    err_lin = np.max(np.abs(eta_lin[-1] - eta_an[-1])) / amplitude
    err_nl = np.max(np.abs(eta_nl[-1]  - eta_an[-1])) / amplitude
    asym_lin = eta_lin[-1].max() + eta_lin[-1].min()
    asym_nl  = eta_nl[-1].max()  + eta_nl[-1].min()
    asym_an  = eta_an[-1].max()  + eta_an[-1].min()
    print(f"               final-frame L_inf / a:  "
          f"linear = {err_lin:.3e},  nonlinear = {err_nl:.3e}")
    print(f"               crest+trough asymmetry:  "
          f"linear = {asym_lin:.3e},  nonlinear = {asym_nl:.3e},  "
          f"analytical = {asym_an:.3e}")

    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="exps/stokes-1d/data",
                    help="directory to write .npz files into")
    ap.add_argument("--eps", type=float, default=1.0,
                    help="epsilon for the 'nonlinear' curve (1.0=full HOS-3, "
                         "0.0=linear, 0.5=half nonlinearity)")
    args = ap.parse_args()

    # ----------- 4 mild-regime cases with different wave shapes ------
    # NOTE: m MUST be even -- k = m*pi/L must equal 2*pi*n/L for some
    # integer n so the Stokes wave closes on the periodic domain.
    # m = 2, 4, 6, 8  ->  1, 2, 3, 4 full wavelengths visible.
    cases = [
        # (m, ka, kh, periods, steps_per_frame)
        # a = ka * L / (m * pi), depth = kh / k
        (2, 0.08,  1.0, 18.0, 20),
        (4, 0.10,  1.5, 14.0, 20),
        (6, 0.12,  1.8, 12.0, 20),
        (8, 0.13,  2.0, 10.0, 20),
    ]
    L = 2.0 * np.pi
    for idx, (m, ka, kh, periods, spf) in enumerate(cases, start=1):
        k = m * np.pi / L
        amplitude = ka / k
        depth = kh / k
        run_case(
            name=f"mild_{idx}",
            N=256, L=L, depth=depth, g=1.0,
            amplitude=amplitude, wave_number_m=m,
            n_frames=90, periods=periods, steps_per_frame=spf,
            out_dir=args.out_dir, eps_nl=args.eps,
        )


if __name__ == "__main__":
    main()
