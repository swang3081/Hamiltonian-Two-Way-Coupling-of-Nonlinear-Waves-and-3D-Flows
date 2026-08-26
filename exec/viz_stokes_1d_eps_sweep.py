"""Plot mean/max Stokes-wave propagation error vs epsilon.

Reads exps/stokes-1d/data/eps_sweep.npz produced by
exec/run_stokes_1d_eps_sweep.py and emits two figures with the same
x-axis (epsilon) and one curve per (case, order) combination -- four
curves total: 2 Stokes initial conditions x 2 HOS orders.

Style mirrors paper/scripts/plot_wave_prop_err.py:  color encodes the
HOS order, marker + linestyle encodes the initial-condition case.

Usage
-----
    python exec/run_stokes_1d_eps_sweep.py     # produces .npz
    python exec/viz_stokes_1d_eps_sweep.py     # produces the figures
"""
from __future__ import annotations

import argparse
import os
import re
import sys

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.family'] = ['Linux Libertine', 'serif']
rcParams['mathtext.fontset'] = 'stix'
rcParams['axes.unicode_minus'] = False


ORDER_COLOR = {2: '#1f77b4', 3: '#d62728'}
CASE_STYLE = [
    {'marker': 'o', 'ls': '-'},
    {'marker': 's', 'ls': '--'},
]


def short_case_label(name: str) -> str:
    """Compact "(ka, kh)" form, e.g. 'ka=0.08, kh=1.0' -> '(0.08, 1.0)'."""
    m = re.match(r'\s*ka\s*=\s*([\d.]+)\s*,\s*kh\s*=\s*([\d.]+)\s*', name)
    if m:
        return f"({m.group(1)}, {m.group(2)})"
    return name


def plot_metric(
    fig_path: str,
    *,
    eps: np.ndarray,
    orders: np.ndarray,
    case_names: list,
    err: np.ndarray,
    ylabel: str,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    linear_pts = []
    nonlinear_pts = []
    for ci, cname in enumerate(case_names):
        for oi, order in enumerate(orders):
            order_i = int(order)
            color = ORDER_COLOR.get(order_i, None)
            cs = CASE_STYLE[ci % len(CASE_STYLE)]
            ax.plot(
                eps, err[ci, oi, :],
                color=color, marker=cs['marker'], linestyle=cs['ls'],
                linewidth=2, markersize=7,
                label=f"O{order_i}, {short_case_label(cname)}",
            )
            for e, v in zip(eps, err[ci, oi, :]):
                if float(e) == 0.0:
                    linear_pts.append((float(e), float(v)))
                if float(e) == 1.0:
                    nonlinear_pts.append((float(e), float(v)))

    for i, (e, v) in enumerate(linear_pts):
        ax.plot(e, v, marker='o', markersize=14,
                markerfacecolor='none', markeredgecolor='black',
                markeredgewidth=1.8, linestyle='None',
                label='Linear' if i == 0 else None)

    for i, (e, v) in enumerate(nonlinear_pts):
        ax.plot(e, v, marker='o', markersize=14,
                markerfacecolor='none', markeredgecolor='#2ca02c',
                markeredgewidth=1.8, linestyle='None',
                label='Nonlinear' if i == 0 else None)

    ax.set_xlabel(r'$\varepsilon$', fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.tick_params(axis='both', labelsize=14)
    ax.grid(True, linestyle='--', alpha=0.5)
    leg = ax.legend(loc='upper right', fontsize=14, frameon=True,
                    markerfirst=False)
    for t in leg.get_texts():
        t.set_ha('right')
    plt.tight_layout(pad=0.2)

    os.makedirs(os.path.dirname(fig_path) or ".", exist_ok=True)
    fig.savefig(fig_path, bbox_inches='tight', pad_inches=0.02)
    png_path = os.path.splitext(fig_path)[0] + '.png'
    fig.savefig(png_path, dpi=200, bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    print(f"saved -> {fig_path}")
    print(f"saved -> {png_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="exps/stokes-1d/data/eps_sweep.npz",
                    help="path to eps_sweep.npz")
    ap.add_argument("--out-dir", default="exps/stokes-1d",
                    help="directory for output figures")
    args = ap.parse_args()

    if not os.path.exists(args.data):
        raise FileNotFoundError(
            f"{args.data} does not exist.  "
            f"Run exec/run_stokes_1d_eps_sweep.py first."
        )
    d = np.load(args.data, allow_pickle=True)
    eps = d['eps']
    orders = d['orders']
    case_names = [str(s) for s in d['case_names']]
    mean_err = d['mean_err']
    max_err = d['max_err']

    plot_metric(
        os.path.join(args.out_dir, 'eps_sweep_mean_error.pdf'),
        eps=eps, orders=orders, case_names=case_names,
        err=mean_err, ylabel='Mean error',
    )
    plot_metric(
        os.path.join(args.out_dir, 'eps_sweep_max_error.pdf'),
        eps=eps, orders=orders, case_names=case_names,
        err=max_err, ylabel='Max error',
    )


if __name__ == "__main__":
    main()
