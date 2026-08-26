import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

from sim.common import CellType

from sim.simulator import BaseSim

from sim.nonlinear_couple_solver import NonlinearWaveCoupleSolver

from sim.proj3dv1 import Project3DV1

from sim.fluid_solver import FluidCoupleSolver


class Sim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[DISPERSIONNLWAVE]"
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
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.98
            gsmooth = 8
            hhsmooth = 4
            hvsmooth = 2
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 1.0
            hos_order = 2

            self._vdt = 1 / 80
            self._total_frame = 300
        elif case == 1:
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
            cfl = 0.25
            hos_order = 2
            self._vdt = 1 / 80
            self._total_frame = 300
        elif case == 2:
            N = 256
            hres = [N, N]
            gres = [N, N // 4, N * 2]
            hL = 5
            gL = 2
            depth = 1
            sample_depth = 0.3
            res_depth = 16
            gdx = gL / N
            hdx = hL / N
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            vbox_center = [-gL * 0.25, 0, 0]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.98
            gsmooth = 8
            hhsmooth = 4
            hvsmooth = 2
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 0.25
            hos_order = 2
            self._vdt = 1 / 80
            self._total_frame = 200
        elif case == 3:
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
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.98
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 2
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 0.25
            hos_order = 2
            self._vdt = 1 / 80
            self._total_frame = 200

        elif case == 4:
            N = 256
            hres = [N, N]
            gres = [N, N // 4, N * 2]
            hL = 5
            gL = 2
            depth = 1
            sample_depth = 0.3
            res_depth = 16
            gdx = gL / N
            hdx = hL / N
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            vbox_center = [-gL * 0.25, 0, 0]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.98
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 2
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 0.25
            hos_order = 2
            self._vdt = 1 / 80
            self._total_frame = 200

        elif case == 5:
            N = 256
            hres = [N, N]
            gres = [N, N // 4, N * 2]
            hL = 5
            gL = 2
            depth = 1
            sample_depth = 0.3
            res_depth = 16
            gdx = gL / N
            hdx = hL / N
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            vbox_center = [-gL * 0.25, 0, 0]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.98
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 2
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 0.25
            hos_order = 3
            self._vdt = 1 / 80
            self._total_frame = 200

        exp_name = f"dispersion-nonlinear-c{args.c}-order{hos_order}-cfl{cfl}-test"
        if args.cosine_bld:
            exp_name += "-cos_bld"
        if args.epsilon != 1.0:
            exp_name += f"-eps{args.epsilon}"
        if args.hybrid_relax_blend:
            exp_name += f"-hybrid{args.sigma_max}"
        elif args.relaxation:
            exp_name += f"-relax{args.sigma_max}"
        if args.sharp_relax:
            exp_name += "-sharp"
        Exporter.init("exps", exp_name)

        self._fluid = FluidCoupleSolver(gres, gdx, smooth_iter=gsmooth, cfl=cfl)
        self._fluid.set_vbox_center(vbox_center)
        self._wave = NonlinearWaveCoupleSolver(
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
            epsilon=args.epsilon,
            hos_order=hos_order,
        )

        self._wave._use_couple_filter = False

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax

        self._projector = Project3DV1(gres)

        hxp, hyp = self._wave.get_grid_point()
        gxp, gyp, gzp = self._fluid.get_grid_point()

        # if case == 0:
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
        self._fluid.export_phi("phi", frame)
        self._fluid.export_height("hbox", frame)
        # self._fluid.export_huy("huybox", frame)
        self._fluid.export_ptcl("flip", frame)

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

        if self._use_hybrid:
            self._substep_hybrid(dt)
        elif self._use_relaxation:
            self._substep_relaxation(dt)
        else:
            self._substep_legacy_blend(dt)

    def _substep_relaxation(self, dt):
        """Relaxation zone coupling: source terms inside Zakharov RHS."""
        # 1. Update phi/geometry
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 2. Sample fluid η as relaxation target BEFORE wave step
        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt)

        # 3. Wave step (implicit η-only relaxation applied after each substep)
        self._wave.step(dt)

        # 4. Clear relaxation targets after step (no lingering state)
        self._wave.clear_relaxation()

        # 5. Fluid height/vel for the 3D solver side
        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._fluid.sample_vel_cell(dt)
        self._fluid.smooth_hvel_padding()
        self._fluid.smooth_hvel_laplace()

        # 6. Wave → fluid velocity BC and fluid pressure solve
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

    def _substep_hybrid(self, dt):
        """Hybrid coupling: legacy blend in core + relaxation in transition band."""
        # 1. Update phi/geometry
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 2. Legacy blend in core BEFORE wave step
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

        # 3. Prepare relaxation targets (transition band only, σ=0 in core)
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=1)

        # 4. Wave step
        self._wave.step(dt)

        # 5. Clear relaxation
        self._wave.clear_relaxation()

        # 6. Wave → fluid velocity BC and fluid pressure solve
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

    def _substep_legacy_blend(self, dt):
        """Legacy blending + spatial ε(x) to suppress NL in forced region."""
        # 1. Build spatial ε(x): 0 in box (suppress NL), 1 outside (full NL)
        self._wave.build_nl_epsilon_field(self._fluid)

        # 2. Wave step — NL terms suppressed inside box by ε(x)
        self._wave.step(dt)

        # 3. Update phi/geometry
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 4. Legacy blend: overwrite η/v in box core with fluid values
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

        # 5. Remove k=0 mode drift
        self._wave._height -= self._wave._height.mean()
        self._wave._uy -= self._wave._uy.mean()

        # 6. Sync ψ to match blended (η, v)
        self._wave._sync_psi()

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
    parser.add_argument("--epsilon", type=float, default=1.0, help="nonlinear strength (0=linear, 1=full nonlinear)")
    parser.add_argument("--relaxation", action="store_true",
                        help="use relaxation zone coupling instead of legacy blending")
    parser.add_argument("--hybrid_relax_blend", action="store_true",
                        help="hybrid: legacy blend in core + relaxation in transition band")
    parser.add_argument("--sigma_max", type=float, default=10.0,
                        help="relaxation strength (1/s), used with --relaxation or --hybrid_relax_blend")
    parser.add_argument("--sharp_relax", action="store_true",
                        help="no transition ramp: σ=σ_max inside box, 0 outside")
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
