import warp as wp

import numpy as np

import os

import trimesh

import open3d as o3d


class Mesh:
    def load_mesh(self, path):
        mesh = trimesh.load(path, process=False)
        self._mesh = mesh

    def scale_mesh(self, scale):
        if not hasattr(self, "_mesh"):
            print("[MESH] Mesh not loaded.")
            return
        self._mesh.apply_scale(scale)

    def scale_sdf(self, scale):
        if not hasattr(self, "_sdf"):
            print("[MESH] SDF not generated.")
            return
        self._sdf *= scale
        self._center *= scale
        self._origin *= scale
        self._dx *= scale

    def gen_sdf(self, res, padding=1.2):
        if not hasattr(self, "_mesh"):
            print("[MESH] Mesh not loaded.")
            return
        verts = np.array(self._mesh.vertices)
        bmin = np.min(verts, axis=0)
        bmax = np.max(verts, axis=0)
        center = (bmin + bmax) / 2.0
        bsize = bmax - bmin
        bmin = center - bsize * padding / 2.0
        bmax = center + bsize * padding / 2.0
        bsize = bmax - bmin

        maxlen = np.max(bsize)
        resx = int(res * bsize[0] / maxlen)
        resy = int(res * bsize[1] / maxlen)
        resz = int(res * bsize[2] / maxlen)
        resx = (resx + 7) // 8 * 8
        resy = (resy + 7) // 8 * 8
        resz = (resz + 7) // 8 * 8
        res = [resx, resy, resz]
        dx = maxlen / np.max(res)

        x_grid = (np.arange(resx) + 0.5) * dx + bmin[0]
        y_grid = (np.arange(resy) + 0.5) * dx + bmin[1]
        z_grid = (np.arange(resz) + 0.5) * dx + bmin[2]
        x, y, z = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        points = points.astype(np.float32)

        mesh_o3d = o3d.geometry.TriangleMesh()
        mesh_o3d.vertices = o3d.utility.Vector3dVector(verts)
        mesh_o3d.triangles = o3d.utility.Vector3iVector(self._mesh.faces)
        mesh_o3d_ = o3d.t.geometry.TriangleMesh.from_legacy(mesh_o3d)
        scene = o3d.t.geometry.RaycastingScene()
        _ = scene.add_triangles(mesh_o3d_)
        sdf = scene.compute_signed_distance(points)
        sdf = sdf.numpy()
        sdf = sdf.reshape(res)
        sdf = sdf.astype(np.float32)

        self._res = res
        self._dx = dx
        self._center = center
        self._origin = bmin
        self._sdf = sdf

    def cache_sdf(self, path, name="sdf"):
        if not hasattr(self, "_sdf"):
            print("SDF not generated.")
            return
        os.makedirs(path, exist_ok=True)
        data = {}
        data["sdf"] = self._sdf
        data["center"] = self._center
        data["origin"] = self._origin
        data["dx"] = self._dx

        np.savez(os.path.join(path, f"{name}.npz"), **data)

    def load_sdf(self, path):
        if not os.path.exists(path):
            print("[MESH] SDF file not found.")
            return
        data = np.load(path)
        self._sdf = data["sdf"]
        self._center = data["center"]
        self._origin = data["origin"]
        self._dx = data["dx"]
