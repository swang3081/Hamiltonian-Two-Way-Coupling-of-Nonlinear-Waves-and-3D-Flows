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
        self._name = "[FRNUMNLWAVE]"
        case = args.c

        N = 64
        hres = [N * 6, N * 3]
        gres = [N * 4, N, N * 2]
        hL = 72
        gL = 24
        depth = 100
        sample_depth = 4.0
        res_depth = 8
        gdx = gL / (N * 4)
        hdx = hL / (N * 6)
        hgloboff = [-hres[0] // 2, -hres[1] // 2]
        hdt = 1 / 100
        padding_mode = "constant"
        hh_coef = 0.2
        hv_coef = 0.98
        gsmooth = 16
        hhsmooth = 4
        hvsmooth = 4
        hhps_coef = 0.8
        hvps_coef = 0.8
        cfl = 0.25
        hos_order = 2
        self._total_frame = 200

        if case == 0:
            self._fr = 0.4
        elif case == 1:
            self._fr = 0.6
        elif case == 2:
            self._fr = 0.7
        elif case == 3:
            self._fr = 0.8
        elif case == 4:
            self._fr = 0.9
        elif case == 5:
            self._fr = 1.0
        elif case == 6:
            self._fr = 1.2
        elif case == 7:
            self._fr = 1.5
        elif case == 8:
            self._fr = 1.8
        elif case == 9:
            self._fr = 2.0

        self._vel = self._fr * np.sqrt(4.8 * 9.8)
        self._vdt = 0.2 / self._vel

        exp_name = f"frnum-nl-c{args.c}-fr{self._fr}-order{hos_order}-cfl{cfl}"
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

        self._wave._use_couple_filter = False

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax
        self._relax_v = args.relax_v

        def solid_update_default_func(solid, dt):
            solid.update_by_vel(dt)
            solid.update_fluid_info(self._fluid)

        self._solid = None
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
            v=wp.vec3f(self._vel, 0.0, 0.0),
        )

        def solid_update_func(solid, dt):
            solid.update_by_vel(dt)
            self._fluid.update_vbox_center(self._solid._pos - wp.vec3(gL * 0.2, 0, 0))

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
        if frame == self._total_frame:
            h = self._wave._height.cpu().numpy()
            vmax = np.max(h) * 0.6
            Exporter.export_field_image(
                h, "height", relative=False, vmin=-vmax, vmax=vmax, dpi=200
            )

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
        """Relaxation zone coupling using battleship step ordering."""
        self._solid_update_func(self._solid, dt)
        self._solid.update_fluid_info(self._fluid)

        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt,
                                       relax_v=self._relax_v)

        self._wave.step(dt)
        self._wave.clear_relaxation()

        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._fluid.sample_vel_cell(dt)
        self._fluid.smooth_hvel_padding()
        self._fluid.smooth_hvel_laplace()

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
        self._solid_update_func(self._solid, dt)

        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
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

        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=1)

        self._wave.step(dt)
        self._wave.clear_relaxation()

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
        self._solid_update_func(self._solid, dt)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        self._wave.build_nl_epsilon_field(self._fluid)

        self._wave.step(dt)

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

        self._wave._height -= self._wave._height.mean()
        self._wave._uy -= self._wave._uy.mean()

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
    parser.add_argument("-c", type=int, default=0, help="case (Froude number index 0-9)")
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
    parser.add_argument("--relax_v", action="store_true",
                        help="also relax wave._uy toward fluid's d(η)/dt target "
                             "(default: relax η only, preserves outgoing waves). "
                             "Turn on when incoming waves drive the box so (η, v) "
                             "stay consistent and FAB velocity BC is correct.")
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
