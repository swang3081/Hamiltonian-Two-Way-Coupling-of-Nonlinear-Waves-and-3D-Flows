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
        self._name = "[SINGLEBOATCOUPLENLWAVE]"
        case = args.c

        if case == 0:
            N = 96
            hres = [N * 6, N * 3]
            gres = [N * 4, N, N * 2]
            hL = 72
            gL = 24
            depth = 3
            sample_depth = 4.0
            res_depth = 8
            gdx = gL / (N * 4)
            hdx = hL / (N * 6)
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 100
            padding_mode = "reflect"
            hh_coef = 0.2
            hv_coef = 0.98
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 0.25
            hos_order = 2

            self._vdt = 1 / 20
            self._total_frame = 200

        elif case == 1:
            N = 96
            hres = [N * 6, N * 3]
            gres = [N * 4, N, N * 2]
            hL = 72
            gL = 24
            depth = 3
            sample_depth = 4.0
            res_depth = 8
            gdx = gL / (N * 4)
            hdx = hL / (N * 6)
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 100
            padding_mode = None
            hh_coef = 0.2
            hv_coef = 0.98
            gsmooth = 16
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.8
            hvps_coef = 0.8
            cfl = 1.0
            hos_order = 2

            self._vdt = 1 / 20
            self._total_frame = 200
            
        exp_name = f"single-boat-couple-nonlinear-c{args.c}-order{hos_order}-cfl{cfl}"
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

        # Boat domain is large (72m) — disable the aggressive per-step
        # spectral filter (1/2 Nyquist) that was designed for ball drop (1.2m).
        # The NL cutoff at 2/3 Nyquist already handles de-aliasing.
        self._wave._use_couple_filter = False

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax

        def solid_update_default_func(solid, dt):
            solid.update_by_vel(dt)
            solid.update_fluid_info(self._fluid)

        self._solid = None
        self._mesh_scale = 1.0
        self._solid_update_func = solid_update_default_func

        self._mesh_scale = 3.0
        self._asset_path = "assets/boat/"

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

        quat = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), wp.pi * 0.015)

        self._solid = RigidBody(
            mesh._sdf,
            mesh._dx,
            origin=mesh._origin,
            pos=wp.vec3f(-18, -0.1, 0.0),
            quat=quat,
            v=wp.vec3f(4, 0.0, 0.0),
        )

        def solid_update_func(solid, dt):
            solid.update_by_vel(dt)
            self._fluid.update_vbox_center(
                self._solid._pos - wp.vec3(gL * 0.2, 0, 0)
            )

        self._fluid.set_vbox_center(self._solid._pos - wp.vec3(gL * 0.2, 0, 0))
        self._solid_update_func = solid_update_func
        gxp, gyp, gzp = self._fluid.get_grid_point()

        self._fluid._levelset._phi.assign(gyp)

        self._solid.update_fluid_info(self._fluid)
        self._fluid.reinit()
        self._fluid.init_ptcl_phi()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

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
        self._fluid.export_phi("phi", frame)
        self._fluid.export_vel("u", frame)
        self._fluid.export_ptcl("flip", frame)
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
        """Relaxation zone coupling: source terms inside Zakharov RHS."""
        # 1. Update solid position first so fluid state reflects new geometry
        self._solid_update_func(self._solid, dt)

        # 2. Update phi/geometry with new solid position
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 3. Sample fluid η as relaxation target BEFORE wave step
        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt)

        # 4. Wave step (implicit η-only relaxation applied after each substep)
        self._wave.step(dt)

        # 5. Clear relaxation targets after step (no lingering state)
        self._wave.clear_relaxation()

        # 6. Fluid height/vel for the 3D solver side
        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._fluid.sample_vel_cell(dt)
        self._fluid.smooth_hvel_padding()
        self._fluid.smooth_hvel_laplace()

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

    def _substep_hybrid(self, dt):
        """Hybrid coupling: legacy blend in core + relaxation in transition band.

        Key insight: blend BEFORE wave.step(), not after.
        This way wave solver sees the fluid state (hull depression) as
        initial conditions and naturally generates outgoing waves from it.

        Order:
          1. Update solid + geometry
          2. Blend η/v in core (overwrite with fluid) + sync ψ
          3. Prepare relaxation (transition band only, σ=0 in core)
          4. wave.step() — core evolves from fluid IC, transition has relax,
             far-field is free. Waves propagate outward naturally.
          5. Fluid pressure solve
        """
        # 1. Update solid position
        self._solid_update_func(self._solid, dt)

        # 2. Update phi/geometry with new solid position
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 3. Legacy blend in core BEFORE wave step:
        #    overwrite η/v with fluid values so wave solver sees hull depression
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
                                       transition_only=1)

        # 5. Wave step: core has fluid IC → waves propagate outward,
        #    transition band has relaxation → smooth handoff to far-field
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
        """Legacy blending + spatial ε(x) to suppress NL in forced region."""
        # 1. Update solid + geometry BEFORE wave step
        self._solid_update_func(self._solid, dt)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 2. Build spatial ε(x): 0 in box (suppress NL), 1 outside (full NL)
        self._wave.build_nl_epsilon_field(self._fluid)

        # 3. Wave step — NL terms suppressed inside box by ε(x)
        self._wave.step(dt)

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
