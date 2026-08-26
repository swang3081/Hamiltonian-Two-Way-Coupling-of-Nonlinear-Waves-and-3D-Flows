import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

from sim.common import CellType

from sim.simulator import BaseSim

from sim.proj3dv1 import Project3DV1

from sim.fluid_solver import FluidCoupleSolver


class Sim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[BALLDROPFLIP]"
        case = args.c

        if case == 0:
            N = 192
            gres = [N, 3 * N // 2, N]
            gL = 1.2
            gdx = gL / N
            vbox_center = [0, gL * 0.25, 0]
            gsmooth = 4

            self._vdt = 1 / 80
            self._total_frame = 300

        self._fluid = FluidCoupleSolver(gres, gdx, smooth_iter=gsmooth, fab_bandwidth=0)
        self._fluid.set_vbox_center(vbox_center)
        self._projector = Project3DV1(gres)

        gxp, gyp, gzp = self._fluid.get_grid_point()

        if case == 0:
            phi1 = gyp - 0.0
            phi2 = np.sqrt((gxp) ** 2 + (gyp - 0.2) ** 2 + (gzp) ** 2) - 0.05

            phi = np.minimum(phi1, phi2)
            self._fluid._levelset._phi.assign(phi)

        self._fluid.mark_cell_type_phi()
        self._fluid.reinit()
        self._fluid.init_ptcl_phi()
        self._fluid.merge_phi_ptcl()
        self._fluid.reinit()

        self.export_data(0)

    def get_dt(self):
        return self._fluid.get_udt()

    def export_data(self, frame):
        if frame == 0:
            Exporter.log(f"{self._name}[METADATA] dx {self._fluid._dx:.6e}")
        self._fluid.export_phi("phi", frame)
        self._fluid.export_ptcl("flip", frame)
        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._fluid.export_height("hbox", frame)

        self._fluid.log_ptcl_info()

    def substep(self, dt):
        self._fluid.clear_u_bc()
        self._fluid.advect(dt)
        self._fluid.push_ptcl_domain()

        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._fluid.reinit()

        self._fluid.apply_gravity(dt)
        self._fluid.p2g()
        self._fluid.extrapolate_weight()
        self._fluid.blend_u_nb()
        self._fluid.backup_vel()
        self._fluid.project(self._projector)
        self._fluid.extrapolate_cell()
        self._fluid.cal_dvel()
        self._fluid.g2p()
        self._fluid.resample()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", type=int, default=0, help="case")
    args = parser.parse_args()

    Exporter.init("exps", f"balldrop-flip-c{args.c}")

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
