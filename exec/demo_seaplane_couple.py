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
        self._name = "[SEAPLANENLWAVE]"
        case = args.c

        if case == 0:
            scale = 0.1
            N = 256
            Nh = 512
            hres = [Nh * 2, Nh // 2]
            gres = [N * 3, N // 2, N]
            hL = 1600 * scale
            gL = 240 * scale
            depth = 100 * scale
            sample_depth = 40 * scale
            res_depth = 16
            gdx = gL / (N * 2)
            hdx = hL / (Nh * 2)
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 200
            padding_mode = None
            hh_coef = 0.2
            hv_coef = 0.99
            gsmooth = 0
            hhsmooth = 2
            hvsmooth = 2
            hhps_coef = 0.9
            hvps_coef = 0.9
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 20
            self._total_frame = 240

        self._scale = scale

        exp_name = f"seaplane-couple-c{args.c}-order{hos_order}-cfl{cfl}-s{scale}"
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

        # Same domain (800m wave / 240m fluid box) as submarine demo — disable
        # the per-step spectral filter that was tuned for tiny ball-drop scale.
        self._wave._use_couple_filter = False

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax

        # Seaplane mesh raw extents ≈ [199.2, 52.7, 152.8] (X=wingspan,
        # Y=height, Z=length). Base mesh_scale = 1.0 yields a ~200×52×150 m
        # plane in the unscaled world; multiplying by self._scale (=0.1)
        # gives a ~20m wingspan × 5.3m tall × 15m long Twin-Otter-class
        # floatplane in a domain that is also shrunk 10× — same plane-to-
        # domain ratio across all scales.
        self._mesh_scale = 0.5 * self._scale
        self._asset_path = "assets/seaplane/"

        mesh_path = os.path.join(self._asset_path, "mesh.obj")
        mesh = Mesh()
        mesh.load_mesh(mesh_path)
        sdf_path = os.path.join(self._asset_path, "sdf.npz")
        if os.path.exists(sdf_path):
            mesh.load_sdf(sdf_path)
        else:
            mesh.gen_sdf(res=256)
        mesh.cache_sdf(self._asset_path)

        mesh.scale_sdf(self._mesh_scale)

        # 90° about +Y maps mesh +Z (length, 152) → world +X (flight direction);
        # mesh +X (wingspan, 199) → world -Z (perpendicular); height stays Y.
        # Extra rotation about world +Z = pitch (nose up if positive, since +X
        # flight axis tilts toward +Y).
        self._pitch = 0.05 * wp.pi   # ~9° nose-up
        quat_y = wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), 0.5 * wp.pi)
        quat_z = wp.quat_from_axis_angle(wp.vec3f(0.0, 0.0, 1.0), self._pitch)
        quat = wp.mul(quat_z, quat_y)

        # Air → water descent profile.
        # vdt = 0.1, total_frame = 300 ⇒ 30s sim. Touchdown at frame 10.
        # Forward speeds follow the submarine's `*scale*3.6` convention so
        # the plane covers a comparable fraction of the (shrunk) domain per
        # second. Vertical speed is derived from init_y/air_time so that
        # touchdown lands exactly at t = self._air_time regardless of scale
        # (matches submarine's pattern of vertical velocities scaling
        # linearly with `scale`, no 3.6 factor).
        self._air_time = 1.0                                   # seconds aloft
        self._init_y = 5.0 * self._scale                       # initial altitude
        self._cruise_y = -6 * self._scale                     # cruise altitude (RigidBody origin Y)
        self._approach_vx = 20.0 * self._scale * 4           # forward speed in air
        self._cruise_vx = 25.0 * self._scale * 4             # forward speed while skimming
        self._descent_vy = (self._cruise_y - self._init_y) / self._air_time  # land at cruise_y at t = air_time

        self._solid = RigidBody(
            mesh._sdf,
            mesh._dx,
            origin=mesh._origin,
            pos=wp.vec3f(-495 * self._scale, self._init_y, 0.0),
            quat=quat,
            v=wp.vec3f(self._approach_vx, self._descent_vy, 0.0),
        )

        # Shift the fluid box backward (-x) by this much relative to the
        # plane so the plane sits closer to the box's +x (front) edge and
        # more wake / spray is captured behind it.
        # Range: 0 (plane centered) up to ~gres[0]*gdx*0.5 = 12 m at scale=0.1.
        # Recommended: 4–8 m at scale=0.1.
        self._plane_front_offset = 120.0 * self._scale  # = 6 m at scale=0.1

        def solid_update_func(solid, dt):
            solid.update_by_vel(dt)
            self._fluid.update_vbox_center(
                wp.vec3f(
                    self._solid._pos[0] - self._plane_front_offset,
                    0,
                    self._solid._pos[2],
                )
            )

        self._fluid.set_vbox_center(
            wp.vec3f(
                self._solid._pos[0] - self._plane_front_offset,
                0,
                self._solid._pos[2],
            )
        )
        self._solid_update_func = solid_update_func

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

        self._fluid.sample_height_cell(merged_solid=True)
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
        self._fluid.export_vorticity("vort", frame)
        self._fluid.export_height("hbox", frame)

        self._fluid.log_ptcl_info()


    def substep(self, dt):
        # Touchdown happens at self._t == self._air_time. Substeps are clamped
        # to frame boundaries by BaseSim.run, and self._air_time = 1.0 = 10*vdt
        # falls exactly on a frame boundary, so vy switches cleanly.
        if self._t < self._air_time:
            self._solid._vel = wp.vec3f(self._approach_vx, self._descent_vy, 0.0)
        else:
            self._solid._vel = wp.vec3f(self._cruise_vx, 0.0, 0.0)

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
        self._solid_update_func(self._solid, dt)

        self._wave.sample_phi_fab(self._fluid)
        self._fluid.resample_fab()
        self._fluid.merge_phi_ptcl()
        self._solid.update_fluid_info(self._fluid)
        self._wave.sample_phi_fab(self._fluid)
        self._fluid.reinit()

        t_only = -1 if self._sharp_relax else 0
        self._wave.prepare_relaxation(self._fluid, sigma_max=self._sigma_max,
                                       transition_only=t_only, vdt=self._vdt)

        self._wave.step(dt)

        self._wave.clear_relaxation()

        self._fluid.sample_height_cell(merged_solid=True)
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

        self._fluid.sample_height_cell(merged_solid=True)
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

        self._fluid.sample_height_cell(merged_solid=True)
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
