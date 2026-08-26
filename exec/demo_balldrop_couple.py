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
        self._name = "[BALLDROPCOUPLE]"
        case = args.c

        if case == 0:
            N = 128
            hres = [N, N]
            gres = [N, 2 * N, N]
            hL = 1.2
            gL = 0.8
            depth = 0.6
            sample_depth = 0.8
            res_depth = 8
            gdx = gL / N
            hdx = hL / N
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            vbox_center = [0, gL * 0.5, 0]
            hdt = 1 / 80
            padding_mode = "reflect"
            hh_coef = 0.05
            hv_coef = 0.992
            gsmooth = 4
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.9
            hvps_coef = 0.9

            self._vdt = 1 / 80
            self._total_frame = 300

        if case == 1:
            N = 128
            hres = [N, N]
            gres = [N, 2 * N, N]
            hL = 1.2
            gL = 0.8
            depth = 0.6
            sample_depth = 0.8
            res_depth = 16
            gdx = gL / N
            hdx = hL / N
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            vbox_center = [0, gL * 0.5, 0]
            hdt = 1 / 80
            padding_mode = "reflect"
            hh_coef = 0.05
            hv_coef = 0.992
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.9
            hvps_coef = 0.9

            self._vdt = 1 / 80
            self._total_frame = 300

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
            cosine_bld=args.cosine_bld,
        )
        self._projector = Project3DV1(gres)

        hxp, hyp = self._wave.get_grid_point()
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
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()

        self.export_data(0)

    def get_dt(self):
        return self._fluid.get_udt()

    def export_data(self, frame):
        self._wave.export_height("ocean", frame)

        if frame == 0:
            Exporter.log(f"{self._name}[METADATA] dx {self._fluid._dx:.6e}")
        self._fluid.export_phi("phi", frame)
        # self._fluid.export_vel("u", frame)
        self._fluid.export_height("hbox", frame)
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
        self._fluid.sample_vel_cell(dt)
        self._fluid.smooth_hvel_padding()
        self._fluid.smooth_hvel_laplace()
        self._wave.cal_vel_laplace()
        self._wave.blend_vel(self._fluid)
        self._wave.smooth_vel_box_poisson(self._fluid)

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
    parser.add_argument("--cosine_bld", action="store_true", help="use cosine blending instead of linear blending")
    args = parser.parse_args()

    exp_name = f"balldrop-couple-c{args.c}"
    if args.cosine_bld:
        exp_name += "-cos_bld"
    Exporter.init("exps", exp_name)

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
