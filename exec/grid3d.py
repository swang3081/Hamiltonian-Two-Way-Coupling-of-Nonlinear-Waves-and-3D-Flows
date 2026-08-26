import sys

sys.path.append("./")

from wp_header import *

import warp as wp
import numpy as np
from expio import Exporter

import trimesh

from sim.simulator import BaseSim

from sim.proj3dv1 import Project3DV1

from sim.fluid_solver import FluidGridSolver

from sim.rigid_body import RigidBody
from sim.sdf import *


class Grid3DSim(BaseSim):
    def __init__(self, args):
        super().__init__(args)
        self._name = "[GRIDSIM]"
        case = args.c
        if case == 0:
            N = 128
            res = [N, N, N]
            L = 1.0
            dx = L / N
            globoff = [0, 0, 0]
            cfl = 1.0

            self._vdt = 0.02
            self._total_frame = 100
        elif case == 1:
            N = 256
            res = [N, N, N]
            L = 1.0
            dx = L / N
            globoff = [0, 0, 0]
            cfl = 1.0

            self._vdt = 0.01
            self._total_frame = 100
        elif case == 3:
            N = 128
            res = [N, N, N]
            L = 1.0
            dx = L / N
            globoff = [0, 0, 0]
            cfl = 1.0

            self._vdt = 1 / 30
            self._total_frame = 100
        elif case == 6:
            N = 256
            res = [N, N, N]
            L = 20.0
            dx = L / N
            globoff = [0, 0, 0]
            cfl = 1.0

            self._vdt = 0.01
            self._total_frame = 2000
        elif case == 7:
            N = 256
            res = [N, 2 * N, N]
            L = 20.0
            dx = L / N
            globoff = [0, 0, 0]
            cfl = 1.0

            self._vdt = 0.01
            self._total_frame = 2000
        elif case == 8:
            # Match demo_dispersion_nonlinear.py combined 2D+3D region:
            #   horizontal = wave grid (hL=5, centered at origin)
            #   vertical   = fluid y extent (gL*0.25=0.5, centered at y=0)
            #   dx         = demo gdx = gL / 256
            hL = 5.0
            gL = 2.0
            dx = gL / 256
            Nx = int(round(hL / dx))
            Ny = 64
            Nz = Nx
            res = [Nx, Ny, Nz]
            globoff = [-Nx // 2, -Ny // 2, -Nz // 2]
            cfl = 0.25

            self._vdt = 1 / 80
            self._total_frame = 200

        exp_name = f"grid3d-c{args.c}-cfl{cfl}"
        Exporter.init("exps", exp_name)

        self._fluid = FluidGridSolver(res, dx, globoff, cfl=cfl)
        self._projector = Project3DV1(res)

        def solid_update_default_func(solid, dt):
            solid.update_by_vel(dt)
            solid.update_fluid_info(self._fluid)

        self._solid = None
        self._solid_update_func = solid_update_default_func

        self._t = 0.0

        xp, yp, zp = self._fluid.get_grid_point()

        if case == 0:
            phi1 = np.sqrt((xp - 0.5) ** 2 + (yp - 0.7) ** 2 + (zp - 0.5) ** 2) - 0.1
            phi2 = yp - 0.4
            phi = np.minimum(phi1, phi2)
            self._fluid._levelset._phi.assign(phi)
        elif case == 1:
            phi1 = np.sqrt((xp - 0.5) ** 2 + (yp - 0.88) ** 2 + (zp - 0.5) ** 2) - 0.11
            phi2 = yp - 0.5
            phi = np.minimum(phi1, phi2)
            self._fluid._levelset._phi.assign(phi)

            s_sdf, s_origin, s_dx = sdf_box(
                center=(0.0, 0.0, 0.0), halfsize=(0.1, 0.1, 0.1), res=64
            )
            self._solid = RigidBody(
                s_sdf,
                s_dx,
                origin=s_origin,
                pos=wp.vec3f(0.5, 0.65, 0.5),
                w=wp.vec3f(0.0, 15.0, 0.0),
            )
        elif case == 6:
            h = 1.0
            R = 6.0
            sigma = 1.0
            A = 1.0
            L = self._fluid._res[0] * self._fluid._dx
            dist = np.sqrt((xp - L / 2.0) ** 2 + (zp - L / 2.0) ** 2)
            mask = dist < R
            bump = np.zeros_like(dist, dtype=np.float32)
            bump[mask] = A * np.exp(- (dist[mask] ** 2) / (2.0 * sigma ** 2))

            phi = yp - (h + bump)
            self._fluid._levelset._phi.assign(phi.astype(np.float32))
        elif case == 7:
            h = 20.0
            R = 6.0
            sigma = 1.0
            A = 2.0
            L = self._fluid._res[0] * self._fluid._dx
            dist = np.sqrt((xp - L / 2.0) ** 2 + (zp - L / 2.0) ** 2)
            mask = dist < R
            bump = np.zeros_like(dist, dtype=np.float32)
            bump[mask] = A * np.exp(- (dist[mask] ** 2) / (2.0 * sigma ** 2))

            phi = yp - (h + bump)
            self._fluid._levelset._phi.assign(phi.astype(np.float32))
        elif case == 8:
            # Match demo_dispersion_nonlinear.py wave initial height:
            #   h(x, z) = 0.1*gL * exp(-(x^2+z^2)/(2*(0.05*gL)^2)) at (0, 0)
            # Fluid surface at y = 0 (matches demo vbox_center=[-0.5, 0, 0] y-component).
            gL_ref = 2.0
            sigma = 0.05 * gL_ref
            A = 0.1 * gL_ref
            dist2 = xp ** 2 + zp ** 2
            bump = A * np.exp(-dist2 / (2.0 * sigma ** 2))

            phi = yp - bump
            self._fluid._levelset._phi.assign(phi.astype(np.float32))
        elif case == 3:
            phi = sdf_box_func(
                xp, yp, zp, center=(0.5, 0.5, 0.5), halfsize=(0.2, 0.2, 0.2)
            )
            self._fluid._levelset._phi.assign(phi)

            s_sdf, s_origin, s_dx = sdf_sphere(
                center=(0.0, 0.0, 0.0), radius=0.4, res=128
            )
            s_sdf = -s_sdf
            self._solid = RigidBody(
                s_sdf,
                s_dx,
                origin=s_origin,
                pos=wp.vec3f(0.5, 0.5, 0.5),
                w=wp.vec3f(0.0, 6.0, 0.0),
            )

        if self._solid is not None:
            self._solid.update_fluid_info(self._fluid)
        else:
            self._fluid.mark_cell_type_phi()
        self._fluid.reinit()

        self.export_data(0)

    def export_data(self, frame):
        # self._fluid.export_phi("phi", frame)
        # self._fluid.export_vel("u", frame)
        self._fluid.sample_height_cell()
        self._fluid.export_height("hbox", frame)
        if self._solid is not None:
            if frame == 0:
                v, f = self._solid.get_mesh_local()
                mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
                Exporter.export_mesh(mesh, "solid")

            transform = self._solid.get_transform()
            Exporter.export_transform(transform, "solid", frame)

    def get_dt(self):
        return self._fluid.get_udt()

    def substep(self, dt):
        self._fluid.advect(dt)
        self._fluid.clear_u_bc()
        if self._solid is not None:
            self._solid_update_func(self._solid, dt)
        else:
            self._fluid.mark_cell_type_phi()
        self._fluid.reinit()
        self._fluid.apply_gravity(dt)
        self._fluid.project(self._projector)
        self._fluid.extrapolate_cell()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", type=int, default=0, help="case")
    args = parser.parse_args()

    Exporter.set_sync_func(wp.synchronize)

    solver = Grid3DSim(args)
    solver.run()
