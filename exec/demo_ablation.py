import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

from sim.common import CellType

from sim.simulator import BaseSim

from sim.couple_solver import WaveCoupleSolver

from sim.proj3dv1 import Project3DV1

from sim.fluid_solver import FluidCoupleSolver


class Sim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[ABLATION]"
        case = args.c

        N = 256
        hres = [N * 2, N * 2]
        gres = [N, N // 2, N]
        hL = 20
        gL = 10
        depth = 10
        sample_depth = 7.2
        res_depth = 8
        gdx = gL / N
        hdx = hL / (N * 2)
        hgloboff = [-hres[0] // 2, -hres[1] // 2]
        vbox_center = [0, 0, 0]
        hdt = 1 / 80
        padding_mode = None
        hh_coef = 0.1
        hv_coef = 0.995
        gsmooth = 2
        hhsmooth = 16
        hvsmooth = 16
        hhps_coef = 1.0
        hvps_coef = 1.0
        hgsmooth = False

        self._vdt = 1 / 30
        self._total_frame = 200

        if case == 1:
            hh_coef = 0.0
            hv_coef = 0.0
            hhsmooth = 0
            hvsmooth = 0
        elif case == 2:
            hhsmooth = 0
            hvsmooth = 0
        elif case == 3:
            hhsmooth = 0
            hvsmooth = 0
            hgsmooth = True
        elif case == 4:
            hh_coef = 0.0
            hv_coef = 0.0
            hhps_coef = 1.0
            hvps_coef = 1.0

        self._fluid = FluidCoupleSolver(gres, gdx, smooth_iter=gsmooth)
        self._fluid.set_vbox_center(vbox_center)
        self._wave = WaveCoupleSolver(
            hres,
            hdx,
            hgloboff,
            depth,
            sample_depth,
            res_depth,
            hdt,
            padding_mode,
            hh_coef,
            hv_coef,
            hhsmooth,
            hvsmooth,
            hhps_coef,
            hvps_coef,
            hgsmooth,
        )
        self._projector = Project3DV1(gres)

        hxp, hyp = self._wave.get_grid_point()
        gxp, gyp, gzp = self._fluid.get_grid_point()

        self._wave.init_spectrum(4, [2, 1], 3e3, 0.35)

        self._wave.sample_phi(self._fluid)
        self._fluid.mark_cell_type_phi()
        self._fluid.reinit()

        self._wave.update_vel_horizontal()
        self._wave.sample_vel(self._fluid, CellType.FLUID)
        self._wave.sample_vel(self._fluid, CellType.FAB, bc=True)
        self._fluid.project(self._projector)
        self._fluid.extrapolate_cell()
        self._fluid.g2p_ctype(CellType.FLUID)
        self._fluid.g2p_ctype(CellType.FAB)

        # phi0 = self._fluid._levelset._phi.numpy()
        # phi1 = np.sqrt((gxp) ** 2 + (gyp - 1) ** 2 + (gzp) ** 2) - 0.3
        # phi = np.minimum(phi0, phi1)
        # self._fluid._levelset._phi.assign(phi)

        self._fluid.init_ptcl_phi()
        self._fluid.merge_phi_ptcl()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._wave.blend_height(self._fluid)

        self.export_data(0)

    def get_dt(self):
        return self._fluid.get_udt()

    def export_data(self, frame):
        self._wave.export_height("ocean", frame)
        self._wave.export_uy("uocean", frame)

        if frame == 0:
            Exporter.log(f"{self._name}[METADATA] dx {self._fluid._dx:.6e}")
        self._fluid.export_phi("phi", frame)
        # self._fluid.export_vel("u", frame)
        self._fluid.export_height("hbox", frame)
        self._fluid.export_huy("huybox", frame)
        self._fluid.export_ptcl("flip", frame)

        self._fluid.log_ptcl_info()

    def substep(self, dt):
        self._fluid.clear_u_bc()
        self._fluid.advect(dt)
        self._fluid.update_vbox_by_vel(dt)
        self._fluid.delete_ptcl_domain()

        self._wave.step(dt)

        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._wave.cal_height_laplace()
        self._wave.blend_height(self._fluid)
        self._wave.smooth_height_box_poisson(self._fluid)
        self._wave.smooth_height_box(self._fluid)
        self._fluid.sample_vel_cell(dt)
        self._fluid.smooth_hvel_padding()
        self._fluid.smooth_hvel_laplace()
        self._wave.cal_vel_laplace()
        self._wave.blend_vel(self._fluid)
        self._wave.smooth_vel_box_poisson(self._fluid)
        self._wave.smooth_vel_box(self._fluid)

        self._wave.update_vel_horizontal()

        self._fluid.apply_gravity(dt)
        self._fluid.p2g()
        self._fluid.extrapolate_weight()
        self._fluid.blend_u_nb()
        self._fluid.backup_vel()
        self._wave.sample_vel(self._fluid, CellType.FAB, bc=True)
        self._fluid.project(self._projector)
        self._fluid.extrapolate_cell()
        self._fluid.cal_dvel()
        self._fluid.g2p()
        self._fluid.g2p_ctype(CellType.FAB)
        self._fluid.delete_ptcl_boundary()
        self._fluid.resample()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", type=int, default=0, help="case")
    args = parser.parse_args()

    Exporter.init("exps", f"ablation-c{args.c}")

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
