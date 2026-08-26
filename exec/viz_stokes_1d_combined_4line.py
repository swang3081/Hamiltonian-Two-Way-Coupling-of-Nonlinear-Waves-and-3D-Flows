"""Overlay 4 curves per panel: linear, two epsilon runs, and analytical Stokes.

Reads case_mild_{1..4}.npz from TWO run directories -- one produced with the
full nonlinear solver (eps=1.0) and one with a partial-nonlinearity run
(e.g. eps=0.5).  Each panel draws:

    Linear            (eps=0, blue)          -- from the eps=1.0 dir's eta_lin
    Nonlinear eps=0.5 (orange)               -- eta_nl from the eps05 dir
    Nonlinear eps=1.0 (green)                -- eta_nl from the primary dir
    Analytical Stokes (black dashed)         -- eta_an (same in both)

Usage
-----
    python exec/run_stokes_1d_combined.py --out-dir exps/stokes-1d/data
    python exec/run_stokes_1d_combined.py --eps 0.5 \
        --out-dir exps/stokes-1d-eps05/data
    python exec/viz_stokes_1d_combined_4line.py
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Linux Libertine", "serif"]
plt.rcParams["mathtext.fontset"] = "cm"
plt.rcParams["axes.unicode_minus"] = False


COLOR_LIN = "#1976D2"   # blue
COLOR_E05 = "#E64A19"   # orange
COLOR_E10 = "#2E7D32"   # green
COLOR_AN  = "black"


def load_case(path: str) -> dict:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} does not exist.  Run exec/run_stokes_1d_combined.py first."
        )
    d = np.load(path)
    return {k: d[k] for k in d.files}


def plot_panel(ax, full: dict, eps05: dict, eps_lo: float, eps_hi: float,
               show_legend: bool) -> None:
    final = -1
    ax.plot(full["x"], full["eta_lin"][final],
            color=COLOR_LIN, linewidth=1.4, label=r"Linear")
    ax.plot(eps05["x"], eps05["eta_nl"][final],
            color=COLOR_E05, linewidth=1.4,
            label=rf"Nonlinear $\varepsilon={eps_lo:g}$")
    ax.plot(full["x"], full["eta_nl"][final],
            color=COLOR_E10, linewidth=1.4,
            label=rf"Nonlinear $\varepsilon={eps_hi:g}$")
    ax.plot(full["x"], full["eta_an"][final],
            color=COLOR_AN, linewidth=1.2, linestyle="--",
            label="Analytical 2nd-order Stokes")
    ax.set_xlabel(r"$x$", fontsize=20)
    ax.set_ylabel(r"$\eta(x)$", fontsize=20)
    ax.tick_params(axis="both", labelsize=16)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(float(full["x"][0]), float(full["x"][-1]))

    ka = float(full["k"]) * float(full["amplitude"])
    kh = float(full["k"]) * float(full["depth"])
    T  = float(full["periods"])
    ax.set_title(
        f"$ka = {ka:.3f}$,  $kh = {kh:.1f}$,  "
        f"$t = {T:.0f}\\,T_\\mathrm{{lin}}$",
        fontsize=20,
    )

    if show_legend:
        ax.legend(loc="lower left", fontsize=15)


def plot_grid(fulls: list, eps05s: list, eps_lo: float, eps_hi: float,
              out_path: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.94, bottom=0.08,
                        wspace=0.14, hspace=0.32)

    for i, (ax, full, e05) in enumerate(zip(axes.flat, fulls, eps05s)):
        plot_panel(ax, full, e05, eps_lo, eps_hi, show_legend=(i == 0))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"saved -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-dir", default="exps/stokes-1d/data",
                    help="dir with the eps=1.0 (full nonlinear) run")
    ap.add_argument("--eps05-dir", default="exps/stokes-1d-eps05/data",
                    help="dir with the partial-nonlinearity run")
    ap.add_argument("--eps-lo", type=float, default=0.5,
                    help="epsilon used for the --eps05-dir run (legend label)")
    ap.add_argument("--eps-hi", type=float, default=1.0,
                    help="epsilon used for the --full-dir run (legend label)")
    ap.add_argument("--out", default="exps/stokes-1d/combined_4line.pdf",
                    help="output figure path")
    args = ap.parse_args()

    fulls = [load_case(os.path.join(args.full_dir,  f"case_mild_{i}.npz"))
             for i in (1, 2, 3, 4)]
    eps05s = [load_case(os.path.join(args.eps05_dir, f"case_mild_{i}.npz"))
              for i in (1, 2, 3, 4)]
    plot_grid(fulls, eps05s, args.eps_lo, args.eps_hi, args.out)


if __name__ == "__main__":
    main()
