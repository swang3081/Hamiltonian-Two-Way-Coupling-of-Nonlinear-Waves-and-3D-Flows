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
        self._name = "[BALLDROPCOUPLENLWAVE]"
        case = args.c

        if case == 0:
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
            hdt = 1 / 160
            padding_mode = "reflect"
            hh_coef = 0.05
            hv_coef = 0.992
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.9
            hvps_coef = 0.9
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 80
            self._total_frame = 300

        exp_name = f"balldrop-couple-nonlinear-c{args.c}-order{hos_order}-cfl{cfl}"
        if args.integrator != "ifab2":
            exp_name += f"-{args.integrator}"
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
        if args.relax_v:
            exp_name += "-relaxv"
        if args.relax_psi:
            exp_name += "-relaxpsi"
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
        # self._wave._use_paper_lowpass = False

        # Wave time integrator selection (default 'ifab2' keeps original behavior).
        # 'ifeuler' = first-order exponential (integrating-factor) Euler.
        self._wave._integrator = args.integrator


        self._projector = Project3DV1(gres)

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax
        self._relax_v = args.relax_v
        self._relax_psi = args.relax_psi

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
        self._fluid.export_height("hbox", frame)
        self._fluid.export_ptcl("flip", frame)

        self._fluid.log_ptcl_info()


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
        """Relaxation zone coupling: source terms inside Zakharov RHS.

        Mirrors submarine demo's order so FAB phi and FAB velocity BC
        reference the SAME (post-step) wave time. Stale fluid state is
        OK for prepare_relaxation — the relaxation target only lags the
        fluid by one substep.
        """
        # Phase A: prep (uses stale fluid state from end of prev substep).
        # No solid here — geometry is determined purely by phi.
        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt,
                                       relax_v=self._relax_v,
                                       relax_psi=self._relax_psi)

        # Phase B: advance wave (with η relaxation — v too if --relax_v)
        self._wave.step(dt)
        self._wave.clear_relaxation()

        # Phase C: smooth wave into FAB ring so fluid-matched wave extends
        # into the few-cell boundary zone where σ=0.
        self._wave.cal_height_laplace()
        self._wave.smooth_height_box_poisson(self._fluid)
        self._wave.cal_vel_laplace()
        self._wave.smooth_vel_box_poisson(self._fluid)

        # Phase D: refresh FAB phi with FRESH (stepped) wave so FAB phi
        # and FAB velocity BC (set later via update_vel_horizontal +
        # sample_vel(FAB, bc=True)) are time-consistent.
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # Phase E: fluid height/vel for the 3D solver side
        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._fluid.sample_vel_cell(dt)
        self._fluid.smooth_hvel_padding()
        self._fluid.smooth_hvel_laplace()

        # Phase F: Wave → fluid velocity BC and fluid pressure solve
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
        """Hybrid coupling: legacy blend in core + relaxation in transition band.

        Blend BEFORE wave.step() so wave solver sees fluid state (ball
        depression) as initial conditions and naturally generates outgoing
        waves from it.
        """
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
                                       transition_only=1, relax_v=self._relax_v,
                                       relax_psi=self._relax_psi)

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
        """Legacy blending + spatial ε(x) to suppress NL in forced region.

        Order matches submarine demo: wave.step first, then sample_phi_fab
        with fresh wave so FAB phi and FAB velocity are time-consistent.
        """
        # Phase A: build ε(x) mask using stale fluid state — fine because
        # the mask is just a spatial indicator (in/out of box).
        self._wave.build_nl_epsilon_field(self._fluid)

        # Phase B: wave step — NL terms suppressed inside box by ε(x)
        self._wave.step(dt)

        # Phase C: refresh FAB phi with fresh (stepped) wave
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._fluid.mark_cell_type_phi()
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # Phase D: legacy blend — wave ← fresh fluid in box core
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

        # Phase E: remove k=0 drift + sync ψ
        # self._wave._height -= self._wave._height.mean()
        # self._wave._uy -= self._wave._uy.mean()
        # self._wave._sync_psi()

        # Phase F: Wave → fluid velocity BC and fluid pressure solve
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
    parser.add_argument("--integrator", type=str, default="ifab2",
                        choices=["ifab2", "ifeuler", "rk4"],
                        help="wave solver time integrator: 'ifab2' (default, "
                             "integrating-factor Adams-Bashforth-2), 'ifeuler' "
                             "(first-order exponential Euler), or 'rk4'")
    parser.add_argument("--cosine_bld", action="store_true", help="use cosine blending instead of linear blending")
    parser.add_argument("--epsilon", type=float, default=0.8, help="nonlinear strength (0=linear, 1=full nonlinear)")
    parser.add_argument("--relaxation", action="store_true",
                        help="use relaxation zone coupling instead of legacy blending")
    parser.add_argument("--hybrid_relax_blend", action="store_true",
                        help="hybrid: legacy blend in core + relaxation in transition band")
    parser.add_argument("--sigma_max", type=float, default=10.0,
                        help="relaxation strength (1/s), used with --relaxation or --hybrid_relax_blend")
    parser.add_argument("--sharp_relax", action="store_true",
                        help="no transition ramp: σ=σ_max inside box, 0 outside")
    parser.add_argument("--relax_v", action="store_true",
                        help="also relax wave._uy toward fluid's d(η)/dt target "
                             "(default: relax η only, preserves outgoing waves). "
                             "Turn on when incoming waves drive the box so (η, v) "
                             "stay consistent and FAB velocity BC is correct.")
    parser.add_argument("--relax_psi", action="store_true",
                        help="also relax wave._psi toward a Helmholtz-projected "
                             "ψ_target derived from 3D fluid surface (ux, uz). "
                             "v is then re-derived from the relaxed (η, ψ). "
                             "Takes precedence over --relax_v.")
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
