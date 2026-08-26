import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
import torch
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
        self._name = "[TWOBOATNLWAVE]"
        case = args.c

        if case == 0:
            N = 128
            hres = [N * 4, N * 2]
            gres = [N * 4, N, N * 2]
            hL = 180
            gL = 24
            depth = 100
            sample_depth = 4
            res_depth = 8
            gdx = gL / (N * 4)
            hdx = hL / (N * 4)
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.2
            hv_coef = 0.995
            gsmooth = 8
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.98
            hvps_coef = 0.98
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 30
            self._total_frame = 300

        elif case == 1:
            N = 128
            hres = [N * 4, N * 2]
            gres = [N * 4, N, N * 3]
            hL = 180
            gL = 24
            depth = 100
            sample_depth = 4
            res_depth = 8
            gdx = gL / (N * 4)
            hdx = hL / (N * 4)
            hgloboff = [-hres[0] // 2, -hres[1] // 2]
            hdt = 1 / 80
            padding_mode = None
            hh_coef = 0.2
            hv_coef = 0.995
            gsmooth = 8
            hhsmooth = 4
            hvsmooth = 4
            hhps_coef = 0.98
            hvps_coef = 0.98
            cfl = 1
            hos_order = 2

            self._vdt = 1 / 30
            self._total_frame = 300


        exp_name = f"two-boat-couple-nonlinear-c{args.c}-order{hos_order}-cfl{cfl}"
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

        self._fluids = []
        self._fluids.append(
            FluidCoupleSolver(
                gres, gdx, smooth_iter=gsmooth, fab_bandwidth=8, cfl=cfl, name="[FLUID0]"
            )
        )
        self._fluids.append(
            FluidCoupleSolver(
                gres, gdx, smooth_iter=gsmooth, fab_bandwidth=8, cfl=cfl, name="[FLUID1]"
            )
        )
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

        # Two-boat domain (hL=180m) is large compared to the ball-drop case
        # for which the aggressive 1/2 Nyquist filter was tuned. The NL cutoff
        # at 2/3 Nyquist already handles de-aliasing, so disable the extra
        # per-step couple filter.
        self._wave._use_couple_filter = False
        # Disable the Craig-Sulem paper low-pass filter so the init_spectrum
        # background waves are not damped to nothing over hundreds of substeps.
        self._wave._use_paper_lowpass = False

        # Coupling mode
        self._use_relaxation = args.relaxation
        self._use_hybrid = args.hybrid_relax_blend
        self._sigma_max = args.sigma_max
        self._sharp_relax = args.sharp_relax
        self._relax_v = args.relax_v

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

        base_quat_boat0 = wp.quat_from_axis_angle(
            wp.vec3f(0.0, 0.0, 1.0), wp.pi * 0.015
        )
        base_pos_boat0 = wp.vec3f(-18, -0.1, 0.0)

        self._solids = []
        self._solids.append(
            RigidBody(
                mesh._sdf,
                mesh._dx,
                origin=mesh._origin,
                pos=base_pos_boat0,
                quat=base_quat_boat0,
            )
        )

        def animate_boat0_func(x):
            w_ = 1 / (1.5 * wp.pi)
            a = 1.8
            z = a * wp.sin((x - base_pos_boat0.x) * w_)
            pos = wp.vec3(x, base_pos_boat0.y, z)

            orient = wp.vec2f(1.0, -a * w_ * wp.cos((x - base_pos_boat0.x) * w_))
            angle = wp.atan2(orient.y, orient.x)
            quat = (
                wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), angle)
                * base_quat_boat0
            )
            quat = wp.normalize(quat)
            return pos, quat, angle

        def solid_update_boat0_func(fluid, solid, dt, old=False):
            dt = float(dt)
            vel = 7.2
            pos_old, quat_old, angle_old = animate_boat0_func(solid._pos.x)
            pos_new, quat_new, angle_new = animate_boat0_func(solid._pos.x + dt * vel)

            solid._vel = (pos_new - pos_old) / dt
            solid._w = wp.vec3f(0.0, (angle_new - angle_old) / dt, 0.0)

            if old:
                solid._pos = pos_old
                solid._quat = quat_old
            else:
                solid.update_by_vel(dt)

            fluid.update_vbox_center(solid._pos - wp.vec3(gL * 0.25, 0, 0))

        solid_update_boat0_func(self._fluids[0], self._solids[0], 1 / 80, old=True)
        self._solid_update_funcs = []
        self._solid_update_funcs.append(solid_update_boat0_func)

        angle_boat1 = -wp.pi * 0.13
        base_quat_boat1 = wp.quat_from_axis_angle(wp.vec3f(0.0, 1.0, 0.0), -angle_boat1)
        base_pos_boat1 = wp.vec3f(-54, -0.1, 12)

        self._solids.append(
            RigidBody(
                mesh._sdf,
                mesh._dx,
                origin=mesh._origin,
                pos=base_pos_boat1,
                quat=base_quat_boat1,
                density=0.4e3,
            )
        )

        def solid_update_boat1_func(fluid, solid, dt, old=False):
            solid.clear_rbd_state()
            solid.accumulate_fluid_forces(fluid._pressure, fluid, dt)
            s = 6400
            solid.accumulate_global_control(
                wp.vec3f(s, 0.0, s * wp.tan(angle_boat1 * (1 - self._t / 8))),
                wp.vec3f(0.0, 0.0, 0.0),
            )
            solid.update_by_rbd(dt)

            fluid.update_vbox_center(solid._pos - wp.vec3(gL * 0.25, 0, 0))

        self._fluids[1].update_vbox_center(
            self._solids[1]._pos - wp.vec3(gL * 0.25, 0, 0)
        )
        self._solid_update_funcs.append(solid_update_boat1_func)

        np.random.seed(0)
        self._wave.init_spectrum(
            10,
            [-1, 0],
            8e3,
            -0.5,
        )

        for i in range(len(self._fluids)):
            self._wave.sample_phi(self._fluids[i])
            self._solids[i].update_fluid_info(self._fluids[i])
            self._fluids[i].reinit()
            self._fluids[i].init_ptcl_phi()
            self._fluids[i].merge_phi_ptcl()
            self._solids[i].update_fluid_info(self._fluids[i])
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].reinit()

        self._wave.update_vel_horizontal()
        for i in range(len(self._fluids)):
            self._wave.sample_vel(self._fluids[i], CellType.FLUID)
            self._wave.sample_vel(self._fluids[i], CellType.FAB, bc=True)
            self._fluids[i].project(self._projector)
            self._fluids[i].backup_pressure(self._projector._solver._x)
            self._fluids[i].extrapolate_cell()
            self._fluids[i].g2p_ctype(CellType.FLUID)
            self._fluids[i].g2p_ctype(CellType.FAB)

            self._fluids[i].sample_height_cell()
            self._fluids[i].smooth_height_padding()
            self._fluids[i].smooth_height_laplace()
            self._wave.blend_height(self._fluids[i], 0.0)
            self._wave.smooth_height_box_poisson(self._fluids[i])

        self.export_data(0)

    def get_dt(self):
        udt = 1e3
        for i in range(len(self._fluids)):
            udt = min(udt, self._fluids[i].get_udt())
        return udt

    def export_data(self, frame):
        if frame == 0:
            for i in range(len(self._fluids)):
                Exporter.log(f"{self._name}[METADATA] dx {self._fluids[i]._dx:.6e}")

            for i in range(len(self._solids)):
                v, f = self._solids[i].get_mesh_local()
                mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
                Exporter.log(
                    f'{self._name}[METADATA] mesh_scale "{self._asset_path}" {self._mesh_scale:.6e}'
                )
                Exporter.export_mesh(mesh, f"solid{i}")

        for i in range(len(self._solids)):
            Exporter.export_transform(
                self._solids[i].get_transform(), f"solid{i}", frame
            )
        self._wave.export_height("ocean", frame)
        for i in range(len(self._fluids)):
            self._fluids[i].export_phi(
                f"phi{i}", frame, smooth_phi_fab=True, wave=self._wave
            )
            self._fluids[i].export_vel(f"u{i}", frame)
            self._fluids[i].export_ptcl(f"flip{i}", frame)
            self._fluids[i].export_vorticity(f"vort{i}", frame)
            self._fluids[i].export_height(f"hbox{i}", frame)

            self._fluids[i].log_ptcl_info()

    # ---- multi-fluid helpers ----------------------------------------------

    def _build_combined_nl_epsilon_field(self):
        """Combine per-fluid ε(x) masks: NL is suppressed where ANY fluid box
        covers (i.e. ε = min over fluids of (1 − σ_i / σ_max)).
        """
        eps = None
        for fluid in self._fluids:
            self._wave.compute_relax_targets(fluid, sigma_max=1.0, transition_only=0)
            eps_i = (1.0 - self._wave._relax_sigma).clone()
            eps = eps_i if eps is None else torch.minimum(eps, eps_i)
        self._wave._nl_epsilon_field = eps
        # Reset relax buffers so subsequent prepare_relaxation calls reallocate
        self._wave._relax_sigma = None
        self._wave._relax_target_h = None
        self._wave._relax_target_v = None

    def _prepare_relaxation_multi(self, sigma_max, transition_only=0, vdt=None,
                                  relax_v=False):
        """Multi-fluid analogue of NonlinearWaveCoupleSolver.prepare_relaxation.

        For each fluid, samples its η/v onto the wave grid and builds σ(x);
        results are merged by taking the maximum σ across fluids (with the
        target_h/target_v of the dominating fluid). Outside all box footprints,
        target_h falls back to the wave's own η so the wave is unconstrained
        in the far field — same convention as the single-fluid solver.
        """
        sigma_acc = None
        target_h_acc = None
        target_v_acc = None

        for fluid in self._fluids:
            fluid.sample_height_cell()
            fluid.smooth_height_padding()
            fluid.smooth_height_laplace()
            self._wave.compute_relax_targets(
                fluid, sigma_max, transition_only=transition_only
            )
            sigma_i = self._wave._relax_sigma.clone()
            target_h_i = self._wave._relax_target_h.clone()
            target_v_i = self._wave._relax_target_v.clone()
            if sigma_acc is None:
                sigma_acc = sigma_i
                target_h_acc = target_h_i
                target_v_acc = target_v_i
            else:
                dominates = sigma_i > sigma_acc
                sigma_acc = torch.where(dominates, sigma_i, sigma_acc)
                target_h_acc = torch.where(dominates, target_h_i, target_h_acc)
                target_v_acc = torch.where(dominates, target_v_i, target_v_acc)

        mask = (sigma_acc > 0).float()
        target_h_acc = mask * target_h_acc + (1.0 - mask) * self._wave._height
        sigma_acc = mask * sigma_max

        self._wave._relax_target_h = target_h_acc
        self._wave._relax_target_v = target_v_acc
        self._wave._relax_sigma = sigma_acc
        self._wave._relax_sigma_max = sigma_max

        # Frame-rate v target from consecutive η snapshots (matches the
        # single-fluid prepare_relaxation logic).
        if not hasattr(self._wave, '_prev_relax_target_h'):
            self._wave._prev_relax_target_h = self._wave._relax_target_h.clone()
            self._wave._relax_target_v = self._wave._uy.clone()
        else:
            dt_v = vdt if vdt is not None else 1.0
            self._wave._relax_target_v = (
                self._wave._relax_target_h - self._wave._prev_relax_target_h
            ) / max(dt_v, 1e-6)
            self._wave._prev_relax_target_h = self._wave._relax_target_h.clone()

        self._wave._relax_v_enabled = bool(relax_v)

    # ---- substep dispatch -------------------------------------------------

    def substep(self, dt):
        for i in range(len(self._fluids)):
            self._fluids[i].clear_u_bc()
            self._fluids[i].advect(dt)
            self._fluids[i].delete_ptcl_domain()

        if self._use_hybrid:
            self._substep_hybrid(dt)
        elif self._use_relaxation:
            self._substep_relaxation(dt)
        else:
            self._substep_legacy_blend(dt)

    def _substep_relaxation(self, dt):
        """Relaxation zone coupling: source terms inside Zakharov RHS."""
        # Phase A: prep — solid + geometry update per fluid
        for i in range(len(self._fluids)):
            self._solid_update_funcs[i](self._fluids[i], self._solids[i], dt)
            self._solids[i].update_fluid_info(self._fluids[i])

        t_only = -1 if self._sharp_relax else 0
        self._prepare_relaxation_multi(
            sigma_max=self._sigma_max, transition_only=t_only,
            vdt=self._vdt, relax_v=self._relax_v,
        )

        # Phase B: advance wave (with η relaxation — v too if --relax_v)
        self._wave.step(dt)
        self._wave.clear_relaxation()

        # Phase C: smooth wave into FAB ring per fluid
        for i in range(len(self._fluids)):
            self._wave.cal_height_laplace()
            self._wave.smooth_height_box_poisson(self._fluids[i])
            self._wave.cal_vel_laplace()
            self._wave.smooth_vel_box_poisson(self._fluids[i])

        # Phase D: refresh FAB phi with FRESH (stepped) wave per fluid
        for i in range(len(self._fluids)):
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].resample_fab()
            self._fluids[i].merge_phi_ptcl()
            self._solids[i].update_fluid_info(self._fluids[i])
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].reinit()

        # Phase E: fluid height/vel for the 3D side
        for i in range(len(self._fluids)):
            self._fluids[i].sample_height_cell()
            self._fluids[i].smooth_height_padding()
            self._fluids[i].smooth_height_laplace()
            self._fluids[i].sample_vel_cell(dt)
            self._fluids[i].smooth_hvel_padding()
            self._fluids[i].smooth_hvel_laplace()

        # Phase F: Wave → fluid velocity BC and fluid pressure solve
        self._wave.update_vel_horizontal()

        for i in range(len(self._fluids)):
            self._fluids[i].apply_gravity(dt)
            self._fluids[i].p2g()
            self._fluids[i].extrapolate_weight()
            self._fluids[i].blend_u_nb()
            self._fluids[i].backup_vel()
            self._wave.sample_vel(self._fluids[i], CellType.FAB, bc=True)
            self._fluids[i].project(self._projector)
            self._fluids[i].backup_pressure(self._projector._solver._x)
            self._fluids[i].extrapolate_cell()
            self._fluids[i].cal_dvel()
            self._fluids[i].g2p()
            self._fluids[i].g2p_ctype(CellType.FAB)
            self._fluids[i].delete_ptcl_boundary()
            self._fluids[i].resample()

    def _substep_hybrid(self, dt):
        """Hybrid coupling: legacy blend in core + relaxation in transition band.

        Blend BEFORE wave.step() so wave solver sees fluid state (hull
        depression) as initial conditions and naturally generates outgoing
        waves from it.
        """
        # 1. Solid + geometry update per fluid
        for i in range(len(self._fluids)):
            self._solid_update_funcs[i](self._fluids[i], self._solids[i], dt)
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].resample_fab()
            self._fluids[i].merge_phi_ptcl()
            self._solids[i].update_fluid_info(self._fluids[i])
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].reinit()

        # 2. Legacy blend in core BEFORE wave step (per fluid)
        for i in range(len(self._fluids)):
            self._fluids[i].sample_height_cell()
            self._fluids[i].smooth_height_padding()
            self._fluids[i].smooth_height_laplace()
            self._wave.cal_height_laplace()
            self._wave.blend_height(self._fluids[i])
            self._wave.smooth_height_box_poisson(self._fluids[i])
            self._fluids[i].sample_vel_cell(dt)
            self._fluids[i].smooth_hvel_padding()
            self._fluids[i].smooth_hvel_laplace()
            self._wave.cal_vel_laplace()
            self._wave.blend_vel(self._fluids[i])
            self._wave.smooth_vel_box_poisson(self._fluids[i])

        # 3. Prepare relaxation targets (transition band only, σ=0 in core)
        self._prepare_relaxation_multi(
            sigma_max=self._sigma_max, transition_only=1,
            vdt=self._vdt, relax_v=self._relax_v,
        )

        # 4. Wave step
        self._wave.step(dt)

        # 5. Clear relaxation
        self._wave.clear_relaxation()

        # 6. Wave → fluid velocity BC and fluid pressure solve
        self._wave.update_vel_horizontal()

        for i in range(len(self._fluids)):
            self._fluids[i].apply_gravity(dt)
            self._fluids[i].p2g()
            self._fluids[i].extrapolate_weight()
            self._fluids[i].blend_u_nb()
            self._fluids[i].backup_vel()
            self._wave.sample_vel(self._fluids[i], CellType.FAB, bc=True)
            self._fluids[i].project(self._projector)
            self._fluids[i].backup_pressure(self._projector._solver._x)
            self._fluids[i].extrapolate_cell()
            self._fluids[i].cal_dvel()
            self._fluids[i].g2p()
            self._fluids[i].g2p_ctype(CellType.FAB)
            self._fluids[i].delete_ptcl_boundary()
            self._fluids[i].resample()

    def _substep_legacy_blend(self, dt):
        """Legacy blending + spatial ε(x) to suppress NL in forced regions."""
        # Phase A: prep — solid update + geometry per fluid; combined ε(x)
        for i in range(len(self._fluids)):
            self._solid_update_funcs[i](self._fluids[i], self._solids[i], dt)
            self._solids[i].update_fluid_info(self._fluids[i])
        self._build_combined_nl_epsilon_field()

        # Phase B: wave step — NL terms suppressed inside any box by ε(x)
        self._wave.step(dt)

        # Phase C: refresh FAB phi with fresh (stepped) wave per fluid
        for i in range(len(self._fluids)):
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].resample_fab()
            self._fluids[i].merge_phi_ptcl()
            self._solids[i].update_fluid_info(self._fluids[i])
            self._wave.sample_phi_fab(self._fluids[i])
            self._fluids[i].reinit()

        # Phase D: legacy blend — wave ← fresh fluid in box core, per fluid
        for i in range(len(self._fluids)):
            self._fluids[i].sample_height_cell()
            self._fluids[i].smooth_height_padding()
            self._fluids[i].smooth_height_laplace()
            self._wave.cal_height_laplace()
            self._wave.blend_height(self._fluids[i])
            self._wave.smooth_height_box_poisson(self._fluids[i])
            self._fluids[i].sample_vel_cell(dt)
            self._fluids[i].smooth_hvel_padding()
            self._fluids[i].smooth_hvel_laplace()
            self._wave.cal_vel_laplace()
            self._wave.blend_vel(self._fluids[i])
            self._wave.smooth_vel_box_poisson(self._fluids[i])

        # Phase E: remove k=0 drift + sync ψ
        self._wave._height -= self._wave._height.mean()
        self._wave._uy -= self._wave._uy.mean()
        self._wave._sync_psi()

        # Phase F: Wave → fluid velocity BC and fluid pressure solve
        self._wave.update_vel_horizontal()

        for i in range(len(self._fluids)):
            self._fluids[i].apply_gravity(dt)
            self._fluids[i].p2g()
            self._fluids[i].extrapolate_weight()
            self._fluids[i].blend_u_nb()
            self._fluids[i].backup_vel()
            self._wave.sample_vel(self._fluids[i], CellType.FAB, bc=True)
            self._fluids[i].project(self._projector)
            self._fluids[i].backup_pressure(self._projector._solver._x)
            self._fluids[i].extrapolate_cell()
            self._fluids[i].cal_dvel()
            self._fluids[i].g2p()
            self._fluids[i].g2p_ctype(CellType.FAB)
            self._fluids[i].delete_ptcl_boundary()
            self._fluids[i].resample()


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
                             "(default: relax η only, preserves outgoing waves).")
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Sim(args)
    solver.run()
