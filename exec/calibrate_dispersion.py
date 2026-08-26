"""Calibrate the 3D solver's effective dispersion law (Schreck 2022, Sec 6).

Reproduces the standing-wave experiment from
  "Coupling 3D Liquid Simulation with 2D Wave Propagation ..." (Schreck &
  Wojtan, CGF/Eurographics 2022), Section 6 "Matching wave behaviors":

    "we initialize a standing wave of wavelength lambda centered within a
     virtual wave tank of size l = 2*lambda. We then begin the simulation and
     measure the height H(t) of the point in the center of the tank over time.
     Next, we apply an FFT on H(t) and identify the frequency of the spectrum
     with the highest amplitude to compute f and omega = 2*pi*f."

For each wavelength we measure the 3D solver's effective angular frequency
omega_s(k) and compare it to the analytic gravity-wave law
omega_th = sqrt(g * k * tanh(k * h)).  The ratio omega_s / omega_th is the
per-wavelength dispersion-correction factor; the paper reports a single
constant d ~= 1.4 works well for FLIP.  This script reports:

  * omega_s(k) and omega_s/omega_th for every wavelength,
  * the best single constant d (least-squares fit omega_s ~= d * omega_th),
  * whether a single constant is actually adequate (spread of the ratios).

Crucially the experiment is run at the SAME dx / dt / cfl / solver as the main
hybrid sim, so the resulting d is valid for *this* configuration -- Schreck's
own Sec 6 notes the effective law depends on the discretization parameters,
which is exactly why their published 1.4 (calibrated on a different FLIP setup)
need not transfer.

Usage:
    python exec/calibrate_dispersion.py                 # default sweep
    python exec/calibrate_dispersion.py --N 256 --gL 2  # match main sim dx
    python exec/calibrate_dispersion.py --wavelengths 0.2 0.3 0.5 0.75 1.0
    python exec/calibrate_dispersion.py --cfl 0.25 --depth 1.0
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

from sim.proj3dv1 import Project3DV1
from sim.fluid_solver import FluidCoupleSolver


G = 9.8  # must match FluidGridSolver._g (sim/fluid_solver.py)


def omega_theory(k, h, g=G):
    """Analytic gravity-wave dispersion omega = sqrt(g k tanh(k h))."""
    return np.sqrt(g * k * np.tanh(k * h))


def measure_surface_height(fluid, ic, kc):
    """Surface elevation at column (ic, kc) via phi zero-crossing in y.

    Scans the column top-down for the highest sign change of the (signed-
    distance) level set, then linearly interpolates the y of phi = 0.  More
    robust than the smoothed height field for a small-amplitude standing wave.
    """
    phi = fluid._levelset._phi.numpy()  # (nx, ny, nz)
    dx = float(fluid._dx)
    offy = float(fluid._globoff[1])
    col = phi[ic, :, kc]
    ny = col.shape[0]
    # highest air->water transition (surf_j = first water cell from the top)
    surf_j = None
    for j in range(ny - 1, 0, -1):
        if col[j] <= 0.0 and col[j - 1] > 0.0:
            surf_j = j
            break
    if surf_j is None:
        # fully submerged or fully empty column; fall back to interface nearest 0
        j = int(np.argmin(np.abs(col)))
        return (j + 0.5 + offy) * dx
    a = col[surf_j - 1]   # > 0 (air)
    b = col[surf_j]       # <= 0 (water)
    # zero crossing between cell centers (surf_j-1) and surf_j
    frac = a / (a - b)    # in [0,1]
    y_cross = ((surf_j - 1) + frac + 0.5 + offy) * dx
    return y_cross


def run_one_wavelength(lam, dx, depth, cfl, vdt, n_periods, amp_frac,
                       z_cells, air_headroom_frac, max_frames):
    """Run the standing-wave tank for a single wavelength, return (t, H)."""
    k = 2.0 * np.pi / lam
    om_th = omega_theory(k, depth)
    period = 2.0 * np.pi / om_th

    # Tank geometry (cell counts), all multiples that cover the requested sizes.
    Lx = 2.0 * lam
    res_x = int(round(Lx / dx))
    # vertical: water depth + air headroom (>= half a wavelength so the wave's
    # evanescent vertical structure is not clipped).
    air = max(air_headroom_frac * lam, 6 * dx)
    Ly = depth + air
    res_y = int(round(Ly / dx))
    res_z = int(z_cells)
    gres = [res_x, res_y, res_z]

    # Place the domain at world origin: x,y,z in [0,Lx]x[0,Ly]x[0,Lz].
    vbox_center = [res_x * dx * 0.5, res_y * dx * 0.5, res_z * dx * 0.5]

    fluid = FluidCoupleSolver(
        gres, dx, smooth_iter=4, fab_bandwidth=0, cfl=cfl,
        name="[CALIB]",
    )
    fluid.set_vbox_center(vbox_center)
    projector = Project3DV1(gres)

    # Standing wave: eta(x) = depth + A cos(k (x - lam)), zero velocity.
    # Tank center x = lam is an antinode (zero surface slope at both walls and
    # at center), matching free-slip reflecting walls.
    gxp, gyp, gzp = fluid.get_grid_point()
    amp = amp_frac * lam
    eta = depth + amp * np.cos(k * (gxp - lam))
    phi = gyp - eta
    fluid._levelset._phi.assign(phi.astype(np.float32))

    fluid.mark_cell_type_phi()
    fluid.reinit()
    fluid.init_ptcl_phi()
    fluid.merge_phi_ptcl()
    fluid.reinit()

    kc = res_z // 2

    # Spatial modal projection: a(t) = <H(x) - mean, cos(k(x-lam))> over the
    # surface profile at mid-z.  This integrates over the whole standing wave
    # rather than reading one column, so it is immune to the per-column
    # level-set quantization that flatlines a single-point probe at small
    # amplitude.  a(t) oscillates as cos(omega t); its FFT gives omega_s.
    ix = np.arange(res_x)
    xprof = (ix + 0.5 + float(fluid._globoff[0])) * dx
    mode = np.cos(k * (xprof - lam))
    mode = mode - mode.mean()              # drop the DC overlap
    mode_norm = float(np.sum(mode * mode)) + 1e-12

    def modal_amp():
        fluid.sample_height_cell()
        prof = fluid._height.numpy()[:, kc].astype(np.float64)
        return float(np.sum((prof - prof.mean()) * mode) / mode_norm)

    total_time = n_periods * period
    n_frames = min(int(np.ceil(total_time / vdt)), max_frames)

    ts = np.zeros(n_frames + 1)
    hs = np.zeros(n_frames + 1)
    ts[0] = 0.0
    hs[0] = modal_amp()

    t = 0.0
    for f in range(1, n_frames + 1):
        target = vdt * f
        while t < target:
            udt = fluid.get_udt()
            dt = min(udt, target - t)
            if dt <= 0:
                dt = target - t
            _substep_closed_tank(fluid, projector, dt)
            t += dt
        ts[f] = t
        hs[f] = modal_amp()

    Exporter.log(
        f"[CALIB] lam={lam:.3f} k={k:.3f} grid={gres} "
        f"kh={k*depth:.2f} T_th={period:.3f}s frames={n_frames}"
    )
    return ts, hs, k, om_th


def _substep_closed_tank(fluid, projector, dt):
    """Closed reflecting-wall FLIP substep (mirrors demo_balldrop_flip)."""
    fluid.clear_u_bc()
    fluid.advect(dt)
    fluid.push_ptcl_domain()
    fluid.merge_phi_ptcl()
    fluid.mark_cell_type_phi()
    fluid.reinit()
    fluid.apply_gravity(dt)
    fluid.p2g()
    fluid.extrapolate_weight()
    fluid.blend_u_nb()
    fluid.backup_vel()
    fluid.project(projector)
    fluid.extrapolate_cell()
    fluid.cal_dvel()
    fluid.g2p()
    fluid.resample()


def estimate_omega(ts, hs, omega_hint=None, band=3.0):
    """Dominant angular frequency of H(t) via FFT with parabolic peak refine.

    Returns omega = 2*pi*f_peak.  Uniform sampling at dt = mean(diff(ts)) is
    assumed (the frame loop records at fixed vdt boundaries).

    omega_hint: if given, the peak is searched only within
        [omega_hint/band, omega_hint*band].  This rejects the high-frequency
        surface-reconstruction noise that can otherwise outvote the physical
        peak for under-resolved (short) wavelengths.
    """
    h = hs - np.mean(hs)
    n = len(h)
    dt = float(np.mean(np.diff(ts)))
    # Hann window to suppress spectral leakage from the finite record.
    win = np.hanning(n)
    H = np.fft.rfft(h * win)
    mag = np.abs(H)
    omega = 2.0 * np.pi * np.fft.rfftfreq(n, d=dt)

    # candidate bins: skip DC, optionally restrict to a band around the hint
    valid = np.ones(len(mag), dtype=bool)
    valid[0] = False
    if omega_hint is not None:
        valid &= (omega >= omega_hint / band) & (omega <= omega_hint * band)
        if not np.any(valid):
            valid = np.ones(len(mag), dtype=bool)
            valid[0] = False

    cand = np.where(valid)[0]
    pk = cand[int(np.argmax(mag[cand]))]

    # parabolic interpolation around the peak bin for sub-bin accuracy
    delta = 0.0
    if 1 <= pk < len(mag) - 1:
        a, b, c = mag[pk - 1], mag[pk], mag[pk + 1]
        denom = (a - 2 * b + c)
        if abs(denom) > 1e-20:
            delta = float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
    f_peak = (pk + delta) / (n * dt)
    return 2.0 * np.pi * f_peak


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--N", type=int, default=256,
                        help="cells across gL (sets dx = gL/N; match main sim)")
    parser.add_argument("--gL", type=float, default=2.0,
                        help="reference domain length used to define dx")
    parser.add_argument("--depth", type=float, default=1.0,
                        help="water depth h used in tank AND in omega_theory")
    parser.add_argument("--cfl", type=float, default=1.0,
                        help="CFL number (match the main sim case)")
    parser.add_argument("--vdt", type=float, default=1.0 / 80,
                        help="frame dt / sampling interval (match main sim)")
    parser.add_argument("--wavelengths", type=float, nargs="+",
                        default=[0.6, 0.8, 1.0, 1.25],
                        help="wavelengths (m) to probe. NOTE: this solver kills "
                             "many standing modes within a few frames (grid / "
                             "projection-nullspace alignment); such runs are "
                             "auto-flagged 'reliable=NO' (decay~0). The defaults "
                             "are wavelengths that sustain a clean oscillation at "
                             "dx=gL/N=2/256. If you change N/gL, expect a "
                             "different surviving subset and read the 'reliable' "
                             "column rather than trusting every row.")
    parser.add_argument("--n_periods", type=float, default=6.0,
                        help="number of wave periods to simulate per wavelength")
    parser.add_argument("--amp_frac", type=float, default=0.04,
                        help="standing-wave amplitude as a fraction of lambda")
    parser.add_argument("--z_cells", type=int, default=32,
                        help="cells in the (uniform) z direction. Keep >=32: a "
                             "thinner slab (AMG tile_dim z<4) makes the "
                             "multigrid pressure solve diverge to NaN.")
    parser.add_argument("--air_headroom_frac", type=float, default=0.6,
                        help="air gap above water as fraction of lambda")
    parser.add_argument("--max_frames", type=int, default=2000,
                        help="hard cap on frames per wavelength")
    parser.add_argument("--decay_thresh", type=float, default=0.25,
                        help="min surviving-amplitude ratio (last quarter rms / "
                             "first quarter rms) for a wavelength to be trusted")
    parser.add_argument("--out", type=str, default="dispersion-calib",
                        help="experiment name under exps/")
    args = parser.parse_args()

    Exporter.init("exps", args.out)
    Exporter.set_sync_func(wp.synchronize)

    dx = args.gL / args.N
    Exporter.log(
        f"[CALIB] dx={dx:.6e} depth={args.depth} cfl={args.cfl} "
        f"vdt={args.vdt:.6e} g={G}"
    )

    rows = []
    for lam in args.wavelengths:
        ts, hs, k, om_th = run_one_wavelength(
            lam, dx, args.depth, args.cfl, args.vdt,
            args.n_periods, args.amp_frac, args.z_cells,
            args.air_headroom_frac, args.max_frames,
        )
        om_s = estimate_omega(ts, hs, omega_hint=om_th)
        ratio = om_s / om_th
        cells_per_lambda = lam / dx
        # Reliability: did the standing wave survive the record, or did it damp
        # away?  A decayed signal leaves only near-DC noise, so its measured
        # frequency is meaningless.  Compare rms of the first vs last quarter.
        h0 = hs - np.mean(hs)
        q = max(len(h0) // 4, 1)
        rms_first = float(np.std(h0[:q]))
        rms_last = float(np.std(h0[-q:]))
        decay = rms_last / max(rms_first, 1e-12)
        reliable = decay > args.decay_thresh
        rows.append((lam, k, cells_per_lambda, om_th, om_s, ratio,
                     decay, float(reliable)))
        Exporter.log(
            f"[CALIB] lam={lam:.3f}  cells/lam={cells_per_lambda:6.1f}  "
            f"omega_th={om_th:.4f}  omega_s={om_s:.4f}  ratio={ratio:.4f}  "
            f"decay={decay:.3f}  reliable={reliable}"
        )

    rows = np.array(rows)  # (M, 8)
    lam_a, k_a, cpl_a, omth_a, oms_a, ratio_a, decay_a, rel_a = rows.T
    rel_mask = rel_a > 0.5

    # Best single constant d on the RELIABLE points only:
    #   least-squares omega_s ~= d * omega_th
    if np.any(rel_mask):
        d_ls = float(np.sum(oms_a[rel_mask] * omth_a[rel_mask])
                     / np.sum(omth_a[rel_mask] ** 2))
        d_mean = float(np.mean(ratio_a[rel_mask]))
        d_std = float(np.std(ratio_a[rel_mask]))
    else:
        d_ls = d_mean = d_std = float("nan")

    print("\n" + "=" * 86)
    print("Effective dispersion of the 3D solver (Schreck 2022, Sec 6)")
    print("=" * 86)
    print(f"{'lambda':>8} {'cells/lam':>10} {'omega_th':>10} "
          f"{'omega_s':>10} {'ratio':>8} {'decay':>8} {'reliable':>9}")
    for lam, k, cpl, omth, oms, ratio, decay, rel in rows:
        print(f"{lam:8.3f} {cpl:10.1f} {omth:10.4f} {oms:10.4f} "
              f"{ratio:8.4f} {decay:8.3f} {'yes' if rel > 0.5 else 'NO':>9}")
    print("-" * 86)
    print(f"Reliable wavelengths used              : "
          f"{int(rel_mask.sum())}/{len(rows)} "
          f"(decay > {args.decay_thresh})")
    print(f"Best single constant d (least squares) : {d_ls:.4f}")
    print(f"Mean of per-wavelength ratios          : {d_mean:.4f} "
          f"(std {d_std:.4f})")
    print(f"Schreck et al. published value (FLIP)  : ~1.40")
    if np.isfinite(d_std) and d_std / max(abs(d_mean), 1e-9) > 0.08:
        print("NOTE: reliable ratios still vary by >8% -- a single constant is "
              "only an approximation; a per-k law omega_s(k) fits better.")
    print("=" * 86 + "\n")

    # Save CSV + plot next to the experiment.
    out_dir = Exporter._exp_dir
    csv_path = os.path.join(out_dir, "dispersion_calib.csv")
    np.savetxt(
        csv_path, rows,
        header="lambda,k,cells_per_lambda,omega_theory,omega_sim,ratio,"
               "decay,reliable",
        delimiter=",", comments="",
    )
    Exporter.log(f"[CALIB] wrote {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rel = rel_mask
        unrel = ~rel_mask
        kk = np.linspace(k_a.min() * 0.9, k_a.max() * 1.05, 200)
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].plot(kk, omega_theory(kk, args.depth), "k-", label="theory")
        if np.isfinite(d_ls):
            ax[0].plot(kk, d_ls * omega_theory(kk, args.depth), "C1--",
                       label=f"d*theory (d={d_ls:.3f})")
        ax[0].plot(k_a[rel], oms_a[rel], "C0o", label="3D solver (reliable)")
        if np.any(unrel):
            ax[0].plot(k_a[unrel], oms_a[unrel], "x", color="0.6",
                       label="3D solver (damped/unreliable)")
        ax[0].set_xlabel("k (1/m)")
        ax[0].set_ylabel("omega (rad/s)")
        ax[0].set_title("Effective dispersion law")
        ax[0].legend()
        ax[0].grid(True, alpha=0.3)

        if np.isfinite(d_ls):
            ax[1].axhline(d_ls, color="C1", ls="--", label=f"d_ls={d_ls:.3f}")
        ax[1].axhline(1.4, color="C3", ls=":", label="Schreck 1.4")
        ax[1].axhline(1.0, color="0.5", ls="-", lw=0.8)
        ax[1].plot(lam_a[rel], ratio_a[rel], "C0o-", label="reliable")
        if np.any(unrel):
            ax[1].plot(lam_a[unrel], ratio_a[unrel], "x", color="0.6",
                       label="damped/unreliable")
        ax[1].set_xlabel("wavelength (m)")
        ax[1].set_ylabel("omega_s / omega_th")
        ax[1].set_title("Per-wavelength correction factor")
        ax[1].legend()
        ax[1].grid(True, alpha=0.3)

        fig.tight_layout()
        png_path = os.path.join(out_dir, "dispersion_calib.png")
        fig.savefig(png_path, dpi=150)
        plt.close(fig)
        Exporter.log(f"[CALIB] wrote {png_path}")
    except Exception as e:  # plotting is optional
        Exporter.log(f"[CALIB] plot skipped: {e}")


if __name__ == "__main__":
    main()
