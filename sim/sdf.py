import numpy as np


def sdf_sphere_func(x, y, z, center=(0, 0, 0), radius=1):
    phi = (
        np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2 + (z - center[2]) ** 2)
        - radius
    )
    return phi


def sdf_sphere(center=(0, 0, 0), radius=1, res=64, padding=1.2):
    res = (res + 7) // 8 * 8
    L = 2 * radius * padding
    dx = L / res

    x_grid = (np.arange(res) + 0.5) * dx + center[0] - radius * padding
    y_grid = (np.arange(res) + 0.5) * dx + center[1] - radius * padding
    z_grid = (np.arange(res) + 0.5) * dx + center[2] - radius * padding
    x, y, z = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")

    phi = sdf_sphere_func(x, y, z, center=center, radius=radius)

    origin = np.array(center) - radius * padding

    return phi, origin, dx


def sdf_box_func(x, y, z, center=(0, 0, 0), halfsize=(1, 1, 1)):
    qx = np.abs(x - center[0]) - halfsize[0]
    qy = np.abs(y - center[1]) - halfsize[1]
    qz = np.abs(z - center[2]) - halfsize[2]
    q = np.stack([qx, qy, qz], axis=-1)

    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    phi = outside + inside
    return phi


def sdf_box(center=(0, 0, 0), halfsize=(1, 1, 1), res=64, padding=1.2):
    lhalfsize = np.max(halfsize)
    resx = int(res * halfsize[0] / lhalfsize)
    resy = int(res * halfsize[1] / lhalfsize)
    resz = int(res * halfsize[2] / lhalfsize)
    resx = (resx + 7) // 8 * 8
    resy = (resy + 7) // 8 * 8
    resz = (resz + 7) // 8 * 8
    L = 2 * lhalfsize * padding
    dx = L / np.max([resx, resy, resz])

    x_grid = (np.arange(resx) + 0.5) * dx + center[0] - resx * dx / 2
    y_grid = (np.arange(resy) + 0.5) * dx + center[1] - resy * dx / 2
    z_grid = (np.arange(resz) + 0.5) * dx + center[2] - resz * dx / 2
    x, y, z = np.meshgrid(x_grid, y_grid, z_grid, indexing="ij")

    phi = sdf_box_func(x, y, z, center=center, halfsize=halfsize)
    origin = np.array(center) - (resx * dx / 2, resy * dx / 2, resz * dx / 2)

    return phi, origin, dx
