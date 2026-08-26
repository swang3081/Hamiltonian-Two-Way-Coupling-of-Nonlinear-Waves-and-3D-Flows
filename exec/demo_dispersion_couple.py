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
        self._name = "[DISPERSION]"
        case = args.c

        if case == 0:
            N = 256
            hres = [N, N]
            gres = [N, N // 4, N * 2]
            hL = 5
            gL = 2
            depth = 1
            sample_depth = 0.3
            res_depth = 8
            gdx = gL / N
            hdx = hL / N
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            vbox_center = [-gL * 0.25, 0, 0]
            hdt = 1 / 80
            padding_mode = "reflect"
            hh_coef = 0.1
            hv_coef = 0.98
            gsmooth = 8
            hhsmooth = 4
            hvsmooth = 2
            hhps_coef = 0.8
            hvps_coef = 0.8

            self._vdt = 1 / 80
            self._total_frame = 300

        self._fluid = FluidCoupleSolver(gres, gdx, smooth_iter=gsmooth)
        self._fluid.set_vbox_center(vbox_center)
        self._fluid._cfl = 0.25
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
        )
        self._projector = Project3DV1(gres)

        hxp, hyp = self._wave.get_grid_point()
        gxp, gyp, gzp = self._fluid.get_grid_point()

        if case == 0:
            h = 0.1 * gL * np.exp(-((hxp) ** 2 + (hyp) ** 2) / (2 * (0.05 * gL) ** 2))
            self._wave._height = torch.from_numpy(h).float().cuda()

        self._wave.sample_phi(self._fluid)
        self._fluid.reinit()
        self._fluid.init_ptcl_phi()
        self._fluid.merge_phi_ptcl()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        self._wave.update_vel_horizontal()
        self._wave.sample_vel(self._fluid, CellType.FLUID)
        self._wave.sample_vel(self._fluid, CellType.FAB, bc=True)
        self._fluid.project(self._projector)
        self._fluid.extrapolate_cell()
        self._fluid.g2p_ctype(CellType.FLUID)
        self._fluid.g2p_ctype(CellType.FAB)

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
        # self._fluid.export_phi("phi", frame)
        # self._fluid.export_vel("u", frame)
        self._fluid.export_height("hbox", frame)
        self._fluid.export_huy("huybox", frame)
        # self._fluid.export_ptcl("flip", frame)

        self._export_composite_height("2D_3D_h", frame)

        self._fluid.log_ptcl_info()

    def _export_composite_height(self, name, frame):
        wave_h = self._wave._height.cpu().numpy().copy()
        wave_ox = float(self._wave._origin[0])
        wave_oz = float(self._wave._origin[1])
        wave_dx = float(self._wave._dx)

        fluid_h = self._fluid._height.numpy()
        fluid_ox = float(self._fluid._origin[0])
        fluid_oz = float(self._fluid._origin[2])
        fluid_dx = float(self._fluid._dx)
        fnx, fnz = fluid_h.shape

        wi = np.arange(wave_h.shape[0])
        wk = np.arange(wave_h.shape[1])
        wx = (wi + 0.5) * wave_dx + wave_ox
        wz = (wk + 0.5) * wave_dx + wave_oz
        WX, WZ = np.meshgrid(wx, wz, indexing="ij")

        fi = (WX - fluid_ox) / fluid_dx - 0.5
        fk = (WZ - fluid_oz) / fluid_dx - 0.5
        inside = (fi >= 0) & (fi <= fnx - 1) & (fk >= 0) & (fk <= fnz - 1)

        fi_c = np.clip(fi, 0, fnx - 1)
        fk_c = np.clip(fk, 0, fnz - 1)
        i0 = np.floor(fi_c).astype(np.int64)
        k0 = np.floor(fk_c).astype(np.int64)
        i1 = np.clip(i0 + 1, 0, fnx - 1)
        k1 = np.clip(k0 + 1, 0, fnz - 1)
        di = fi_c - i0
        dk = fk_c - k0
        v = (fluid_h[i0, k0] * (1 - di) * (1 - dk)
             + fluid_h[i1, k0] * di * (1 - dk)
             + fluid_h[i0, k1] * (1 - di) * dk
             + fluid_h[i1, k1] * di * dk)

        out = wave_h.copy()
        out[inside] = v[inside]

        Exporter.export_height(
            out, name, frame, translation=[wave_ox, wave_oz], dx=wave_dx
        )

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
    args = parser.parse_args()

    Exporter.init("exps", f"dispersion-c{args.c}")

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
