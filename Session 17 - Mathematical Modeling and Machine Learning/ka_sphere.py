#!/usr/bin/env -S uv run
"""ka_sphere.py

Draw a sphere by adding three copies of a single Kolmogorov-Arnold edge.
With three inner squares and the outer function u -> u - r², the usual
implicit sphere field already has a [3, 1, 1] KA representation.
Dividing x² + y² + z² = r² by r² and sharing the constant equally gives
phi(t) = (t/r)² - 1/3. The surface is the zero set of the sum of the edges.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv


def phi(t: np.ndarray, radius: float) -> np.ndarray:
    """Evaluate the dimensionless contribution from one Cartesian coordinate."""
    return (t / radius) ** 2 - 1 / 3


def sphere_field(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, radius: float
) -> np.ndarray:
    """Add the three edges. The sum changes sign at the surface."""
    return phi(x, radius) + phi(y, radius) + phi(z, radius)


def sphere_mesh(radius: float, grid_size: int) -> pv.PolyData:
    """Extract the zero surface from a cube with grid_size points per axis."""
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("The radius must be finite and positive.")
    if grid_size < 4:
        raise ValueError("Use at least four grid points per axis.")

    axis = np.linspace(-1.2 * radius, 1.2 * radius, grid_size)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij", sparse=True)
    field = sphere_field(x, y, z, radius)

    spacing = axis[1] - axis[0]
    grid = pv.ImageData(
        dimensions=field.shape, spacing=(spacing,) * 3, origin=(axis[0],) * 3
    )
    # VTK numbers points along x first, then y and z
    grid.point_data["field"] = field.ravel(order="F")
    surface = grid.contour([0.0], scalars="field", method="marching_cubes")
    # The field increases outward. Flip the faces so light strikes the exterior
    return surface.flip_faces()


def main() -> None:
    radius = 1.0
    print("Sphere:       x² + y² + z² = r²")
    print("Shared edge:  phi(t) = (t/r)² - 1/3")
    print("Surface:      phi(x) + phi(y) + phi(z) = 0\n")
    # On the x-axis these points are inside, on and outside the sphere
    x = radius * np.array([0.0, 1.0, 1.2])
    zeros = np.zeros_like(x)
    print("   x/r     F(x, 0, 0)")
    for coordinate, value in zip(x, sphere_field(x, zeros, zeros, radius)):
        print(f"{coordinate / radius:6.2f}    {value:10.6f}")

    print("\n Grid    Vertices    Triangles    Radial RMSE    Max |error|")
    for grid_size in (25, 50, 100):
        mesh = sphere_mesh(radius, grid_size)
        points = np.asarray(mesh.points, dtype=float)
        radial_error = np.linalg.norm(points, axis=1) - radius
        rmse = np.sqrt(np.mean(radial_error**2))
        print(
            f"{grid_size:5}  {mesh.n_points:10,}  {mesh.n_cells:11,}"
            f"    {rmse:11.4e}    {np.max(np.abs(radial_error)):11.4e}"
        )

    # Each marching-cubes face stores a count of three followed by its vertices
    triangles = mesh.faces.reshape(-1, 4)[:, 1:]
    fig = plt.figure(Path(__file__).name, figsize=(7, 6), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.plot_trisurf(
        *points.T,
        triangles=triangles,
        color="steelblue",
        linewidth=0,
        antialiased=False,
    )
    limits = (-1.2 * radius, 1.2 * radius)
    ax.set(xlabel="x", ylabel="y", zlabel="z", xlim=limits, ylim=limits, zlim=limits)
    ax.set_box_aspect((1, 1, 1))
    ax.set_title(f"Zero surface of the KA field (radius {radius:g})")
    plt.show()


if __name__ == "__main__":
    main()
