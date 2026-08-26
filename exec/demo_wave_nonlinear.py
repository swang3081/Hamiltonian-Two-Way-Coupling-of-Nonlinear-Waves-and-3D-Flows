import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

from sim.simulator import BaseSim

from sim.nonlinear_wave_solver import NonlinearWaveSolver


class NonlinearWaveSim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[NL_WAVESIM]"
        case = args.c

        if case == 0:
            # Stokes wave: moderate amplitude, deep water
            N = 512
            res = [N, N]
            L = 20
            depth = 10
            dx = L / N
            globoff = [0, 0]
            hdt = 1 / 80
            padding_mode = None
            epsilon = 1.0
            hos_order = 3

            self._vdt = 1 / 30
            self._total_frame = 100

            self._wave = NonlinearWaveSolver(
                res, dx, globoff, depth, hdt,
                padding_mode=padding_mode,
                epsilon=epsilon,
                hos_order=hos_order,
            )
            self._wave.init_stokes(L * 1e-2, 12)

        elif case == 1:
            # Gaussian bump: nonlinear dispersive evolution
            N = 512
            res = [N, N]
            L = 20
            depth = 10
            dx = L / N
            globoff = [0, 0]
            hdt = 1 / 80
            padding_mode = None
            epsilon = 1.0
            hos_order = 3

            self._vdt = 1 / 30
            self._total_frame = 100

            self._wave = NonlinearWaveSolver(
                res, dx, globoff, depth, hdt,
                padding_mode=padding_mode,
                epsilon=epsilon,
                hos_order=hos_order,
            )

            xp, yp = self._wave.get_grid_point()
            h = (
                0.1 * L
                * np.exp(
                    -((xp - L / 2) ** 2 + (yp - L / 2) ** 2)
                    / (2 * (0.06 * L) ** 2)
                )
            )
            h_t = torch.from_numpy(h).float().cuda()
            v_t = torch.zeros_like(h_t)
            self._wave.set_state(h_t, v_t)

        elif case == 2:
            # Spectrum-initialized ocean with nonlinear evolution
            N = 512
            res = [N, N]
            L = 20
            depth = 10
            dx = L / N
            globoff = [0, 0]
            hdt = 1 / 80
            padding_mode = None
            epsilon = 1.0
            hos_order = 3

            self._vdt = 1 / 30
            self._total_frame = 100

            self._wave = NonlinearWaveSolver(
                res, dx, globoff, depth, hdt,
                padding_mode=padding_mode,
                epsilon=epsilon,
                hos_order=hos_order,
            )
            self._wave.init_spectrum(10, [2, 1], 10e3, 0.35)
            # Convert linear (h, v) state to proper Zakharov (h, psi)
            self._wave.set_state(self._wave._height, self._wave._uy)

        elif case == 3:
            # Second-order only (hos_order=2), for comparison
            N = 512
            res = [2 * N, N]
            L = 20
            depth = 10
            dx = L / N
            globoff = [0, 0]
            hdt = 1 / 80
            padding_mode = None
            epsilon = 1.0
            hos_order = 2

            self._vdt = 1 / 30
            self._total_frame = 100

            self._wave = NonlinearWaveSolver(
                res, dx, globoff, depth, hdt,
                padding_mode=padding_mode,
                epsilon=epsilon,
                hos_order=hos_order,
            )
            self._wave.init_stokes(L * 1e-2, 12)

        elif case == 4:
            # Shallow water with reflecting boundaries
            N = 128
            res = [N, N]
            L = 20
            depth = 1
            dx = L / N
            globoff = [0, 0]
            hdt = 1 / 100
            padding_mode = None
            epsilon = 0.0
            hos_order = 3

            self._vdt = 1 / 100
            self._total_frame = 2000

            self._wave = NonlinearWaveSolver(
                res, dx, globoff, depth, hdt,
                padding_mode=padding_mode,
                epsilon=epsilon,
                hos_order=hos_order,
            )

            xp, yp = self._wave.get_grid_point()
            R = 6.0
            sigma = 1.0
            A = 1.0
            dist = np.sqrt((xp - L / 2.0) ** 2 + (yp - L / 2.0) ** 2)
            mask = dist < R
            bump = np.zeros_like(dist, dtype=np.float32)
            bump[mask] = A * np.exp(-(dist[mask] ** 2) / (2.0 * sigma ** 2))
            h_t = torch.from_numpy(bump).float().cuda()
            v_t = torch.zeros_like(h_t)
            self._wave.set_state(h_t, v_t)

        elif case == 5:
            N = 128
            res = [N, N]
            L = 20
            depth = 20
            dx = L / N
            globoff = [0, 0]
            hdt = 1 / 100
            padding_mode = "reflect"
            epsilon = 0.5
            hos_order = 2

            self._vdt = 1 / 100
            self._total_frame = 2000

            self._wave = NonlinearWaveSolver(
                res, dx, globoff, depth, hdt,
                padding_mode=padding_mode,
                epsilon=epsilon,
                hos_order=hos_order,
            )

            xp, yp = self._wave.get_grid_point()
            R = 6.0
            sigma = 1.0
            A = 2.0
            dist = np.sqrt((xp - L / 2.0) ** 2 + (yp - L / 2.0) ** 2)
            mask = dist < R
            bump = np.zeros_like(dist, dtype=np.float32)
            bump[mask] = A * np.exp(-(dist[mask] ** 2) / (2.0 * sigma ** 2))
            h_t = torch.from_numpy(bump).float().cuda()
            v_t = torch.zeros_like(h_t)
            self._wave.set_state(h_t, v_t)


        # Wave time integrator selection. Default 'ifab2' keeps original
        # behavior; --ifeuler switches to first-order exponential Euler.
        # Only affects the nonlinear (epsilon > 0) path.
        self._wave._integrator = "ifeuler" if getattr(args, "ifeuler", False) else "ifab2"

        # Reviewer's "Airy fix": (1+a^2 k^2) dispersion multiplier + Horvath chop.
        # enable_airy_fix() is a no-op unless epsilon == 0, so the fix can only
        # ever turn on for the pure linear-Airy baseline.
        if getattr(args, "airy_fix", False):
            self._wave.enable_airy_fix()

        airy_tag = "-airyfix" if self._wave.airy_fix_active() else ""
        integ_tag = "-ifeuler" if self._wave._integrator == "ifeuler" else ""
        Exporter.init(
            "exps", f"nlwave-c{args.c}-order{hos_order}-eps{epsilon}{airy_tag}{integ_tag}"
        )
        self.export_data(0)

    def export_data(self, frame):
        self._wave.export_height("ocean", frame)
        self._wave.export_chop("ocean", frame)

    def get_dt(self):
        return self._wave.get_dt()

    def substep(self, dt):
        self._wave.substep(dt)


if __name__ == "__main__":
    from wp_header import *
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", type=int, default=0, help="case")
    parser.add_argument(
        "--ifeuler",
        action="store_true",
        help="Use first-order exponential (integrating-factor) Euler for the "
        "wave time integration instead of the default IF-AB2. Only affects the "
        "nonlinear (epsilon > 0) path.",
    )
    parser.add_argument(
        "--airy_fix",
        action="store_true",
        help="Apply the reviewer's Airy-wave fix: (1+a^2 k^2) nonlinear "
        "dispersion multiplier + Horvath/Tessendorf chop. Only takes effect "
        "when the case uses epsilon=0 (pure linear Airy); ignored otherwise.",
    )
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = NonlinearWaveSim(args)
    solver.run()
