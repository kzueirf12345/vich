import numpy as np

from .CreateSLAE import Grid, a, g


def temperature_field(
    grid: Grid, solution: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_nodes = np.linspace(0.0, 1.0, grid.nx)
    y_nodes = np.linspace(0.0, 1.0, grid.ny)
    temperature = g(x_nodes[None, :], y_nodes[:, None])
    temperature[1:-1, 1:-1] = solution.reshape(grid.ny - 2, grid.nx - 2)
    return x_nodes, y_nodes, temperature


def heat_flux(
    x_nodes: np.ndarray, y_nodes: np.ndarray, temperature: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    gradient_y, gradient_x = np.gradient(temperature, y_nodes, x_nodes, edge_order=2)
    conductivity = a(x_nodes[None, :], y_nodes[:, None])
    return -conductivity * gradient_x, -conductivity * gradient_y
