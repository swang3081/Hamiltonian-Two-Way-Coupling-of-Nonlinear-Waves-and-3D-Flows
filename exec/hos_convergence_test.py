"""Dommermuth-Yue HOS convergence test: error vs wave steepness ka.

For each ka and M in {2, 3}:
  - Init a 5th-order deep-water Stokes wave
  - Run HOS-M for one wave period
  - Measure ||eta_sim(T) - eta_ref(T)||_2
A clean run should show slope ~ M+1 in log-log space (so 3 for M=2, 4 for M=3).

Usage:
    python exec/hos_convergence_test.py
    python exec/hos_convergence_test.py --periods 2 --hdt-frac 3000
Output: hos_convergence_results.json
"""

import sys
sys.path.append("./")

import argparse
import json
import os
import time
import numpy as np
import torch
import warp as wp

from wp_header import *
from expio import Exporter
from sim.nonlinear_wave_solver import NonlinearWaveSolver


def stokes5_deep(xp, t, k, a, w):
    """5th-order deep-water Stokes wave (Skjelbreia-Hendrickson, deep limit).

    eta(x,t) = a*cos(th) + (1/2)*k*a^2*cos(2th) + (3/8)*k^2*a^3*cos(3th)
              + (1/3)*k^3*a^4*cos(4th) + (125/384)*k^4*a^5*cos(5th)
    th = k*x - w*t
    Returns (eta, v) where v = d eta / dt.
    """
    th = k * xp - w * t
    eps = k * a  # wave steepness ka
    eta = a * (
        np.cos(th)
        + 0.5 * eps * np.cos(2 * th)
        + (3.0 / 8.0) * eps**2 * np.cos(3 * th)
        + (1.0 / 3.0) * eps**3 * np.cos(4 * th)
        + (125.0 / 384.0) * eps**4 * np.cos(5 * th)
    )
    # v = d eta / dt = w * a * [sin(th) + k*a*sin(2th) + (9/8)*(ka)^2*sin(3th) + ...]
    v = w * a * (
        np.sin(th)
        + eps * np.sin(2 * th)
        + (9.0 / 8.0) * eps**2 * np.sin(3 * th)
        + (4.0 / 3.0) * eps**3 * np.sin(4 * th)
        + (625.0 / 384.0) * eps**4 * np.sin(5 * th)
    )
    return eta, v


def run_one(ka, hos_order, N, L, depth, wave_number, n_periods, hdt_frac):
    """Run HOS-M with steepness ka for n_periods wave periods. Return error metrics."""
    res = [N, N]
    dx = L / N
    globoff = [0, 0]
    g = 9.8

    k = wave_number * np.pi / L
    # 5th-order deep-water phase speed: w^2 = g*k*(1 + (ka)^2 + (5/4)(ka)^4)
    w = np.sqrt(g * k * (1.0 + ka**2 + 1.25 * ka**4))
    T_period = 2.0 * np.pi / w
    T_total = n_periods * T_period

    hdt = T_period / hdt_frac
    a = ka / k

    solver = NonlinearWaveSolver(
        res, dx, globoff, depth, hdt,
        padding_mode=None,
        epsilon=1.0,
        hos_order=hos_order,
    )

    xp, _ = solver.get_grid_point()
    eta0, v0 = stokes5_deep(xp, 0.0, k, a, w)
    h_t = torch.from_numpy(eta0).float().cuda()
    v_t = torch.from_numpy(v0).float().cuda()
    solver.set_state(h_t, v_t)

    t = 0.0
    n_steps = int(np.ceil(T_total / hdt))
    for _ in range(n_steps):
        dt = min(hdt, T_total - t)
        if dt <= 0:
            break
        solver.substep(dt)
        t += dt

    eta_sim = solver._height.detach().cpu().numpy()
    eta_ref, _ = stokes5_deep(xp, T_total, k, a, w)

    diff = eta_sim - eta_ref
    l2_abs = float(np.sqrt(np.mean(diff**2)))
    linf_abs = float(np.max(np.abs(diff)))
    ref_l2 = float(np.sqrt(np.mean(eta_ref**2)))
    ref_linf = float(np.max(np.abs(eta_ref)))

    return {
        "ka": ka,
        "hos_order": hos_order,
        "amplitude": float(a),
        "wavenumber": float(k),
        "omega": float(w),
        "period": float(T_period),
        "T_total": float(T_total),
        "hdt": float(hdt),
        "n_steps": int(n_steps),
        "l2_abs": l2_abs,
        "linf_abs": linf_abs,
        "l2_rel": l2_abs / max(ref_l2, 1e-30),
        "linf_rel": linf_abs / max(ref_linf, 1e-30),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=512, help="grid resolution per side")
    parser.add_argument("--L", type=float, default=20.0, help="domain length")
    parser.add_argument("--depth", type=float, default=20.0, help="water depth (>>L for deep)")
    parser.add_argument("--wave-number", type=int, default=12,
                        help="wave_number param: k = wave_number*pi/L (12 -> 6 wavelengths in box)")
    parser.add_argument("--periods", type=int, default=1, help="number of wave periods to run")
    parser.add_argument("--hdt-frac", type=int, default=2000,
                        help="time steps per period (larger = smaller hdt)")
    parser.add_argument("--ka-list", type=str,
                        default="0.025,0.04,0.06,0.09,0.13,0.20",
                        help="comma-separated steepness values to sweep")
    parser.add_argument("--orders", type=str, default="2,3",
                        help="comma-separated HOS orders to test")
    parser.add_argument("--out", type=str, default="hos_convergence_results.json")
    args = parser.parse_args()

    Exporter.init("exps", "hos_convergence_test")
    Exporter.set_sync_func(wp.synchronize)

    ka_list = [float(x) for x in args.ka_list.split(",")]
    order_list = [int(x) for x in args.orders.split(",")]

    print(f"Grid       : {args.N}x{args.N}, L={args.L}, depth={args.depth}")
    print(f"k          : {args.wave_number}*pi/L = {args.wave_number*np.pi/args.L:.4f}")
    print(f"kh         : {args.wave_number*np.pi/args.L * args.depth:.2f}  (deep if >> 1)")
    print(f"Periods    : {args.periods}")
    print(f"Steps/per  : {args.hdt_frac}")
    print(f"ka sweep   : {ka_list}")
    print(f"HOS orders : {order_list}")
    print()

    results = []
    for M in order_list:
        for ka in ka_list:
            t0 = time.time()
            r = run_one(ka, M, args.N, args.L, args.depth, args.wave_number,
                        args.periods, args.hdt_frac)
            dt_run = time.time() - t0
            r["walltime_s"] = dt_run
            results.append(r)
            print(f"M={M}  ka={ka:.4f}  L2={r['l2_abs']:.3e}  "
                  f"Linf={r['linf_abs']:.3e}  L2_rel={r['l2_rel']:.3e}  "
                  f"({dt_run:.1f}s)")

    out_data = {
        "config": {
            "N": args.N, "L": args.L, "depth": args.depth,
            "wave_number": args.wave_number, "periods": args.periods,
            "hdt_frac": args.hdt_frac, "ka_list": ka_list, "orders": order_list,
        },
        "results": results,
    }
    with open(args.out, "w") as f:
        json.dump(out_data, f, indent=2)
    print(f"\nSaved -> {args.out}")
