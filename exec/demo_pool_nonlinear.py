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

from PIL import Image


@wp.kernel
def add_source_kernel(
    cell_type: wp.array3d(dtype=wp.uint8),
    phi: wp.array3d(dtype=wp.float32),
    dx: float,
    globoff: wp.vec3f,
):
    i, j, k = wp.tid()
    if cell_type[i, j, k] == CellType.AIR:
        pos = (
            wp.vec3f(float(i), float(j), float(k)) + wp.vec3f(0.5, 0.5, 0.5) + globoff
        ) * dx
        p = (
            wp.sqrt(
                (pos.x + 0.07) ** 2.0 + (pos.y - 0.17) ** 2.0 + (pos.z - 0.51) ** 2.0
            )
            - 0.04
        )
        if p < 0.0:
            cell_type[i, j, k] = CellType.FLUID
            phi[i, j, k] = p


def add_source(fluid):
    wp.launch(
        kernel=add_source_kernel,
        dim=fluid._res,
        inputs=[
            fluid._cell_type,
            fluid._levelset._phi,
            fluid._dx,
            fluid._globoff,
        ],
    )


class Sim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[POOLNLWAVE]"
        case = args.c

        # case 0 cfl=1 no
        if case == 0:
            N = 512
            Nh = 1024
            hres = [Nh, Nh]
            gres = [N, N // 2, N]
            hL = 2
            gL = 0.9
            depth = 0.3
            sample_depth = 0.4
            res_depth = 8
            gdx = gL / N
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.2
            hv_coef = 0.99
            gsmooth = 6
            hhsmooth = 12
            hvsmooth = 12
            hhps_coef = 1.0
            hvps_coef = 1.0
            cfl = 0.5
            hos_order = 2

            self._vdt = 1 / 30
            self._total_frame = 300

        elif case == 1:
            N = 512
            Nh = 1024
            hres = [Nh, Nh]
            gres = [N, N // 2, N]
            hL = 2
            gL = 0.9
            depth = 0.3
            sample_depth = 0.4
            res_depth = 16
            gdx = gL / N
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = "reflect"
            hh_coef = 0.2
            hv_coef = 0.99
            gsmooth = 16
            hhsmooth = 12
            hvsmooth = 12
            hhps_coef = 1.0
            hvps_coef = 1.0
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 30
            self._total_frame = 300
        elif case == 2:
            N = 512
            Nh = 1024
            hres = [Nh, Nh]
            gres = [N, N // 2, N]
            hL = 2
            gL = 0.9
            depth = 0.3
            sample_depth = 0.4
            res_depth = 16
            gdx = gL / N
            hdx = hL / Nh
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 160
            padding_mode = "reflect"
            hh_coef = 0.2
            hv_coef = 0.99
            gsmooth = 0
            hhsmooth = 12
            hvsmooth = 12
            hhps_coef = 1.0
            hvps_coef = 1.0
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 30
            self._total_frame = 300
            
        exp_name = f"pool-nonlinear-c{args.c}-order{hos_order}-cfl{cfl}"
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
        if args.lowpass_mode != 'paper':
            exp_name += f"-lp{args.lowpass_mode}"
        if args.lowpass_every != 1:
            exp_name += f"-lpevery{args.lowpass_every}"
        if args.vel_bc_clamp > 0:
            exp_name += f"-vclamp{args.vel_bc_clamp}"
        Exporter.init("exps", exp_name)

        self._fluid = FluidCoupleSolver(gres, gdx, smooth_iter=gsmooth, cfl=cfl)
        self._fluid.set_vbox_center([0.0, 0.1, 0.3])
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
            lowpass_mode=args.lowpass_mode,
            lowpass_every=args.lowpass_every,
        )

        # Safety clamp on the wave→fluid velocity BC (0 = off).
        self._wave._vel_bc_clamp = float(args.vel_bc_clamp)

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax
        self._relax_v = args.relax_v

        # if case == 0:
        mask_path = "assets/pool/mask.png"
        mask = Image.open(mask_path)
        mask = mask.convert("L")
        mask = np.array(mask).T
        mask = mask < 0.5
        self._wave.set_solid_mask(mask)

        self._asset_path = "assets/rock0"

        mesh_path = os.path.join(self._asset_path, "mesh.obj")
        mesh = Mesh()
        mesh.load_mesh(mesh_path)
        sdf_path = os.path.join(self._asset_path, "sdf.npz")
        if os.path.exists(sdf_path):
            mesh.load_sdf(sdf_path)
        else:
            mesh.gen_sdf(res=192)
            mesh.cache_sdf(self._asset_path)

        quat = wp.quat_from_axis_angle(wp.vec3f(1.0, 0.0, 0.0), -wp.pi * 0.5)

        self._solid = RigidBody(
            mesh._sdf,
            mesh._dx,
            origin=mesh._origin,
            quat=quat,
        )

        gxp, gyp, gzp = self._fluid.get_grid_point()

        self._fluid._levelset._phi.assign(gyp)
        add_source(self._fluid)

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
        """Relaxation zone coupling: source terms inside Zakharov RHS."""
        # Phase A: prep (uses stale fluid state from end of prev substep).
        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt,
                                       relax_v=self._relax_v)

        # Phase B: advance wave (with η relaxation — v too if --relax_v)
        self._wave._sync_psi()
        self._wave.step_solid(dt)
        self._wave.clear_relaxation()

        # Phase C: extrapolate solid region and smooth wave into FAB ring
        # self._wave.extrapolate_height_solid()
        # self._wave.extrapolate_vel_solid()
        # self._wave.cal_height_laplace()
        # self._wave.smooth_height_box_poisson(self._fluid)
        # self._wave.cal_vel_laplace()
        # self._wave.smooth_vel_box_poisson(self._fluid)

        # Phase D: refresh FAB phi with FRESH (stepped) wave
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
        add_source(self._fluid)
        self._fluid.delete_ptcl_boundary()
        self._fluid.resample()

    def _substep_hybrid(self, dt):
        """Hybrid coupling: legacy blend in core + relaxation in transition band."""
        # 1. Update phi/geometry
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        # 2. Legacy blend in core BEFORE wave step
        self._fluid.sample_height_cell()
        self._fluid.smooth_height_padding()
        self._fluid.smooth_height_laplace()
        self._wave.extrapolate_height_solid()
        self._wave.extrapolate_vel_solid()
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
                                       transition_only=1, relax_v=self._relax_v)

        # 4. Wave step
        self._wave._sync_psi()
        self._wave.step_solid(dt)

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
        add_source(self._fluid)
        self._fluid.delete_ptcl_boundary()
        self._fluid.resample()

    def _substep_legacy_blend(self, dt):
        """Legacy blending + spatial ε(x) to suppress NL in forced region."""
        # Phase A: build ε mask for NL suppression in forced region
        self._wave.build_nl_epsilon_field(self._fluid)

        # Phase B: wave step — NL terms suppressed inside box by ε(x)
        self._wave.step_solid(dt)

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
        self._wave.extrapolate_height_solid()
        self._wave.extrapolate_vel_solid()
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
        add_source(self._fluid)
        self._fluid.delete_ptcl_boundary()
        self._fluid.resample()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", type=int, default=0, help="case")
    parser.add_argument("--cosine_bld", action="store_true",
                        help="use cosine blending instead of linear blending")
    parser.add_argument("--epsilon", type=float, default=0.2,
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
    parser.add_argument("--lowpass_mode", type=str, default='paper',
                        choices=['paper', 'sharp'],
                        help="state low-pass filter profile: 'paper' = original Craig-Sulem "
                             "(1993) filter (default, every step); 'sharp' = order-16 "
                             "super-Gaussian at 70%% Nyquist, use with --lowpass_every 5.")
    parser.add_argument("--lowpass_every", type=int, default=1,
                        help="apply state low-pass filter every N wave substeps "
                             "(default 1 = every step, original behavior). "
                             "Recommended value with --lowpass_mode sharp: 5.")
    parser.add_argument("--vel_bc_clamp", type=float, default=0.0,
                        help="hard-clamp |u_x|, |u_y|, |u_z| of the depth-layered "
                             "wave→fluid velocity BC to this cap (m/s). 0 = off.")
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
