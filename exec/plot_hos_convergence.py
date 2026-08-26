"""Plot HOS convergence results: log(error) vs log(ka).

Reads JSON produced by hos_convergence_test.py and plots one curve per HOS
order. Fits a line to each curve to extract the empirical convergence slope.
Reference dashed lines show the theoretical slopes M+1 (so 3 for M=2, 4 for M=3).

Usage:
    python exec/plot_hos_convergence.py
    python exec/plot_hos_convergence.py --in hos_convergence_results.json --metric l2_abs
"""

import argparse
import json
import os
import numpy as np
import matplotlib.pyplot as plt


def fit_slope(x, y):
    """Linear fit in log-log space. Returns (slope, intercept)."""
    lx = np.log(x)
    ly = np.log(y)
    A = np.vstack([lx, np.ones_like(lx)]).T
    slope, intercept = np.linalg.lstsq(A, ly, rcond=None)[0]
    return float(slope), float(intercept)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="infile", type=str,
                        default="hos_convergence_results.json")
    parser.add_argument("--metric", type=str, default="l2_abs",
                        choices=["l2_abs", "linf_abs", "l2_rel", "linf_rel"],
                        help="error metric to plot")
    parser.add_argument("--out", type=str, default="hos_convergence.png")
    parser.add_argument("--fit-min-ka", type=float, default=0.0,
                        help="exclude points with ka below this from slope fit")
    parser.add_argument("--fit-max-ka", type=float, default=1.0,
                        help="exclude points with ka above this from slope fit")
    args = parser.parse_args()

    with open(args.infile, "r") as f:
        data = json.load(f)

    results = data["results"]
    by_order = {}
    for r in results:
        by_order.setdefault(r["hos_order"], []).append(r)
    for M in by_order:
        by_order[M].sort(key=lambda r: r["ka"])

    fig, ax = plt.subplots(figsize=(7.5, 6))
    colors = {2: "tab:blue", 3: "tab:orange", 4: "tab:green"}
    markers = {2: "o", 3: "s", 4: "^"}

    print(f"Metric: {args.metric}\n")
    fitted = {}
    for M in sorted(by_order.keys()):
        rs = by_order[M]
        ka = np.array([r["ka"] for r in rs])
        err = np.array([r[args.metric] for r in rs])

        ax.loglog(ka, err, marker=markers.get(M, "o"), color=colors.get(M, "k"),
                  linestyle="-", linewidth=1.5, markersize=8,
                  label=f"HOS-{M} (data)")

        mask = (ka >= args.fit_min_ka) & (ka <= args.fit_max_ka) & (err > 0)
        if mask.sum() >= 2:
            slope, intercept = fit_slope(ka[mask], err[mask])
            fitted[M] = slope
            ka_fit = np.array([ka[mask].min(), ka[mask].max()])
            err_fit = np.exp(intercept) * ka_fit ** slope
            ax.loglog(ka_fit, err_fit, "--", color=colors.get(M, "k"), alpha=0.5,
                      linewidth=1.0, label=f"  fit slope={slope:.2f}")
            print(f"HOS-{M}  empirical slope = {slope:.3f}  (theory: {M+1})")

    # Reference slopes (M+1) anchored to the lowest-ka data point of each order.
    ka_ref_lo = min(min(r["ka"] for r in by_order[M]) for M in by_order)
    ka_ref_hi = max(max(r["ka"] for r in by_order[M]) for M in by_order)
    ka_line = np.array([ka_ref_lo, ka_ref_hi])
    for M in sorted(by_order.keys()):
        rs = sorted(by_order[M], key=lambda r: r["ka"])
        anchor = next((r for r in rs if r[args.metric] > 0), None)
        if anchor is None:
            continue
        order_theory = M + 1
        c = anchor[args.metric] / (anchor["ka"] ** order_theory)
        ax.loglog(ka_line, c * ka_line ** order_theory,
                  ":", color=colors.get(M, "k"), alpha=0.4, linewidth=1.0,
                  label=f"  theory slope={order_theory}")

    ax.set_xlabel(r"wave steepness $ka$", fontsize=12)
    ax.set_ylabel(f"error  ({args.metric})", fontsize=12)
    cfg = data.get("config", {})
    ax.set_title(
        f"HOS convergence  (N={cfg.get('N','?')}, periods={cfg.get('periods','?')}, "
        f"steps/period={cfg.get('hdt_frac','?')})",
        fontsize=11,
    )
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    print(f"\nSaved figure -> {args.out}")

    if len(fitted) >= 2 and 2 in fitted and 3 in fitted:
        diff = fitted[3] - fitted[2]
        print(f"\nSlope difference (HOS-3 minus HOS-2): {diff:.3f}  (theory: 1.0)")


if __name__ == "__main__":
    main()
