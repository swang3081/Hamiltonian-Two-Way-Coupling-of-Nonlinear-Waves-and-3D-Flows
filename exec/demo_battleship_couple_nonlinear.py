import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

import os

from sim.common import CellType

from sim.simulator import BaseSim

from sim.proj3dv1 import Project3DV1

from sim.nonlinear_couple_solver import NonlinearWaveCoupleSolver

from sim.fluid_solver import FluidCoupleSolver

from sim.mesh import Mesh

from sim.rigid_body import RigidBody

import trimesh


class Sim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[BATTLESHIPNLWAVE]"
        case = args.c

        if case == 0:
            scale = 0.05
            Nh = 512
            N = 128
            hres = [Nh*2, Nh//2]
            gres = [N * 2, N, N]
            hL = 1200 * scale
            gL = 240 * scale
            depth = 100 * scale
            sample_depth = 80 * scale
            res_depth = 8
            gdx = gL / (N * 2)
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.99
            gsmooth = 0
            hhsmooth = 2
            hvsmooth = 2
            hhps_coef = 0.98
            hvps_coef = 0.98
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 20
            self._total_frame = 300

        elif case == 1:
            scale = 0.05
            Nh = 512
            N = 192
            hres = [Nh*2, Nh//2]
            gres = [N * 2, N, N]
            hL = 1200 * scale
            gL = 240 * scale
            depth = 100 * scale
            sample_depth = 80 * scale
            res_depth = 8
            gdx = gL / (N * 2)
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.99
            gsmooth = 0
            hhsmooth = 2
            hvsmooth = 2
            hhps_coef = 0.98
            hvps_coef = 0.98
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 20
            self._total_frame = 300

        elif case == 2:
            scale = 0.1
            Nh = 512
            N = 256
            hres = [Nh, Nh//2]
            gres = [N * 2, N, N]
            hL = 1200 * scale
            gL = 240 * scale
            depth = 100 * scale
            sample_depth = 80 * scale
            res_depth = 8
            gdx = gL / (N * 2)
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.99
            gsmooth = 4
            hhsmooth = 2
            hvsmooth = 2
            hhps_coef = 0.98
            hvps_coef = 0.98
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 40
            self._total_frame = 300

        elif case == 3:
            scale = 0.1
            Nh = 512
            N = 256
            hres = [Nh, Nh//2]
            gres = [N * 2, N, N]
            hL = 1200 * scale
            gL = 240 * scale
            depth = 100 * scale
            sample_depth = 80 * scale
            res_depth = 8
            gdx = gL / (N * 2)
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.1
            hv_coef = 0.99
            gsmooth = 0
            hhsmooth = 2
            hvsmooth = 2
            hhps_coef = 0.98
            hvps_coef = 0.98
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 20
            self._total_frame = 245

        self._scale = scale

        exp_name = f"battleship-couple-nonlinear-c{args.c}-order{hos_order}-cfl{cfl}-s{scale}"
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
        self._projector = Project3DV1(gres)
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

        # Battleship domain is very large (hL=1200m) — disable the aggressive
        # per-step spectral filter (1/2 Nyquist) that was designed for the
        # ball-drop case. The NL cutoff at 2/3 Nyquist already handles
        # de-aliasing.
        self._wave._use_couple_filter = False
        # Also disable the Craig-Sulem paper low-pass filter (applied to
        # (η, ψ) every wave substep). It damps a r=0.25 mode by ~2% per step;
        # over hundreds of substeps per fluid frame it wipes out the
        # init_spectrum background waves entirely.
        self._wave._use_paper_lowpass = False

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax
        self._relax_v = args.relax_v

        self._mesh_scale = 78 * self._scale
        self._asset_path = "assets/battleship/"

        mesh_path = os.path.join(self._asset_path, "mesh.obj")
        mesh = Mesh()
        mesh.load_mesh(mesh_path)
        sdf_path = os.path.join(self._asset_path, "sdf.npz")
        if os.path.exists(sdf_path):
            mesh.load_sdf(sdf_path)
        else:
            mesh.gen_sdf(res=192)
            mesh.cache_sdf(self._asset_path)

        mesh.scale_sdf(self._mesh_scale)

        q_y = wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), wp.pi)                                                                                                                                                      
        # q_z = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), - wp.pi / 15)
        # quat = q_z * q_y
        quat = q_y

        self._solid = RigidBody(
            mesh._sdf,
            mesh._dx,
            origin=mesh._origin,
            pos=wp.vec3f(-460 * self._scale, -4.0 * self._scale, 0.0),
            quat=quat,
            density=0.5e3,
            v=wp.vec3f(4.0, 0.0, 0.0),
        )

        def solid_update_func(solid, dt):
            solid.clear_rbd_state()
            solid.accumulate_fluid_forces(self._projector._solver._x, self._fluid, dt)
            solid.accumulate_global_control(
                wp.vec3f(2e7 * self._scale **3, 0.0, 0.0), wp.vec3f(0.0, 0.0, 0.0)
            )
            solid.update_by_rbd(dt)
            self._fluid.set_vbox_center(
                wp.vec3f(self._solid._pos[0], 0, self._solid._pos[2])
            )

        self._fluid.set_vbox_center(
            wp.vec3f(self._solid._pos[0], 0, self._solid._pos[2])
        )

        # [DIAG] scale-alignment check — delete after verification
        print(f"[DIAG] scale={self._scale}  hL={hL} gL={gL} hdx={hdx:.6f} gdx={gdx:.6f}")
        print(f"[DIAG] wave._origin = {self._wave._origin}   (expected HOS half-span = {hL/2})")
        print(f"[DIAG] fluid._origin = {self._fluid._origin}   (box half-span = {[gres[i]*gdx*0.5 for i in range(3)]})")
        print(f"[DIAG] solid._pos = ({self._solid._pos[0]}, {self._solid._pos[1]}, {self._solid._pos[2]})")

        self._solid_update_func = solid_update_func

        np.random.seed(0)
        self._wave.init_spectrum(
            300 * self._scale,
            [-2, -1],
            300e3 * self._scale,
            0.35,
        )
        
        # Flat initial surface (no background wave spectrum).

        self._wave.sample_phi(self._fluid)
        self._solid.update_fluid_info(self._fluid)
        self._fluid.reinit()
        self._fluid.init_ptcl_phi()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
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
        self._wave.blend_height(self._fluid, 0.0)
        self._wave.smooth_height_box_poisson(self._fluid)

        self.export_data(0)

    def get_dt(self):
        return self._fluid.get_udt()

    def export_data(self, frame):
        if frame == 0:
            Exporter.log(f"{self._name}[METADATA] dx {self._fluid._dx:.6e}")

            v, f = self._solid.get_mesh_local()
            mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
            Exporter.log(
                f'{self._name}[METADATA] mesh_scale "{self._asset_path}" {self._mesh_scale:.6e}'
            )
            Exporter.export_mesh(mesh, "solid")

        Exporter.export_transform(self._solid.get_transform(), "solid", frame)
        self._wave.export_height("ocean", frame)
        self._fluid.export_phi("phi", frame, smooth_phi_fab=True, wave=self._wave)
        self._fluid.export_ptcl("flip", frame)
        self._fluid.export_vel("u", frame)
        self._fluid.export_vorticity("vort", frame)
        self._fluid.export_height("hbox", frame)

        self._fluid.log_ptcl_info()

    def substep(self, dt):
        self._fluid.clear_u_bc()
        self._fluid.advect(dt)
        self._fluid.delete_ptcl_domain()

        if self._use_hybrid:
            self._substep_hybrid(dt)
        elif self._use_relaxation:
            self._substep_relaxation(dt)
        else:
            self._substep_legacy_blend(dt)

    def _substep_relaxation(self, dt):
        """Relaxation zone coupling: source terms inside Zakharov RHS.

        Order matches demo_battleship_couple.py (linear) so FAB phi and
        FAB velocity BC reference the SAME wave time. Using a stale fluid
        state for prepare_relaxation is OK — the relaxation target only
        lags the fluid by one substep, same as blend_height in the linear
        demo.
        """
        # Phase A: prep (uses stale fluid state from end of prev substep).
        # Geometry needed only for the σ(x) spatial mask and relax targets.
        self._solid_update_func(self._solid, dt)
        self._solid.update_fluid_info(self._fluid)

        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt,
                                       relax_v=self._relax_v)

        # Phase B: advance wave (with η relaxation — v too if --relax_v)
        self._wave.step(dt)
        self._wave.clear_relaxation()

        # Phase C: smooth wave into FAB ring so fluid-matched wave extends
        # into the few-cell boundary zone where σ=0.
        self._wave.cal_height_laplace()
        self._wave.smooth_height_box_poisson(self._fluid)
        self._wave.cal_vel_laplace()
        self._wave.smooth_vel_box_poisson(self._fluid)

        # Phase D: refresh FAB phi with FRESH (stepped) wave. This is the
        # critical fix: in the previous ordering, sample_phi_fab ran BEFORE
        # wave.step, so FAB phi was one hdt behind FAB velocity (set later
        # by update_vel_horizontal + sample_vel FAB). The resulting pressure
        # solve drained interior for fast waves.
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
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

        Blend BEFORE wave.step() so wave solver sees fluid state (hull
        depression) as initial conditions and naturally generates outgoing
        waves from it.
        """
        # 1. Update solid position
        self._solid_update_func(self._solid, dt)

        # 2. Update phi/geometry
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 3. Legacy blend in core BEFORE wave step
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

        # 4. Prepare relaxation targets (transition band only, σ=0 in core)
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=1, relax_v=self._relax_v)

        # 5. Wave step
        self._wave.step(dt)

        # 6. Clear relaxation
        self._wave.clear_relaxation()

        # 7. Wave → fluid velocity BC and fluid pressure solve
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

        Order matches demo_battleship_couple.py (linear): wave.step first,
        then sample_phi_fab with fresh wave so FAB phi and FAB velocity are
        time-consistent.
        """
        # Phase A: prep (stale fluid state is fine for ε mask)
        self._solid_update_func(self._solid, dt)
        self._solid.update_fluid_info(self._fluid)
        self._wave.build_nl_epsilon_field(self._fluid)

        # Phase B: wave step — NL terms suppressed inside box by ε(x)
        self._wave.step(dt)

        # Phase C: refresh FAB phi with fresh (stepped) wave
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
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
        self._wave._height -= self._wave._height.mean()
        self._wave._uy -= self._wave._uy.mean()
        self._wave._sync_psi()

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
    parser.add_argument("--cosine_bld", action="store_true",
                        help="use cosine blending instead of linear blending")
    parser.add_argument("--epsilon", type=float, default=1.0,
                        help="nonlinear strength (0=linear, 1=full nonlinear)")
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
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
