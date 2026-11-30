from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.CreateSLAE import Grid, GetSLAE, a
from src.heat_field import heat_flux, temperature_field
from src.pcg import pcg
from src.preconditioners import diagonal_preconditioner
from src.test_system import MAX_ITERATIONS, RESIDUAL_TOLERANCE


def show_maximum(
    x_nodes: np.ndarray, y_nodes: np.ndarray, temperature: np.ndarray
) -> None:
    maximum = temperature.max()
    print(f"Максимальная температура: {maximum:.9f}")
    maximum_nodes = np.argwhere(np.isclose(temperature, maximum, rtol=0.0, atol=1e-12))
    for row, column in maximum_nodes:
        print(f"  x={x_nodes[column]:.9f}, y={y_nodes[row]:.9f}")


def show_flux_samples(
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    temperature: np.ndarray,
    flux_x: np.ndarray,
    flux_y: np.ndarray,
) -> None:
    column = np.argmin(np.abs(x_nodes - 0.25))
    for target_y in (0.375, 0.625):
        row = np.argmin(np.abs(y_nodes - target_y))
        x, y = x_nodes[column], y_nodes[row]
        print(f"x={x:.6f}, y={y:.6f}: a={a(x, y):.6f}, T={temperature[row, column]:.6f}, "
              f"q=({flux_x[row, column]:.6f}, {flux_y[row, column]:.6f})")


def plot_fields(
    x_nodes: np.ndarray,
    y_nodes: np.ndarray,
    temperature: np.ndarray,
    flux_x: np.ndarray,
    flux_y: np.ndarray,
    path: Path,
) -> None:
    figure, (temperature_axes, flux_axes) = plt.subplots(
        1, 2, figsize=(10, 4.5), layout="constrained"
    )
    temperature_map = temperature_axes.contourf(
        x_nodes, y_nodes, temperature, levels=30, cmap="inferno"
    )
    figure.colorbar(temperature_map, ax=temperature_axes, label=r"$T$")
    temperature_axes.set_title("Температура")

    flux_magnitude = np.hypot(flux_x, flux_y)
    flux_map = flux_axes.contourf(x_nodes, y_nodes, flux_magnitude, levels=30, cmap="Blues")
    figure.colorbar(flux_map, ax=flux_axes, label=r"$|\mathbf{q}|$")
    samples = slice(5, -5, 9)
    flux_axes.quiver(
        x_nodes[samples], y_nodes[samples], flux_x[samples, samples], flux_y[samples, samples],
        angles="xy", color="black", pivot="middle"
    )
    flux_axes.set_title("Тепловой поток")

    for axes in (temperature_axes, flux_axes):
        axes.set_xlabel("$x$")
        axes.set_ylabel("$y$")
        axes.set_aspect("equal")

    figure.savefig(path)
    plt.close(figure)


def main() -> None:
    grid = Grid(128, 128)
    matrix, b = GetSLAE(grid)
    solution, residuals = pcg(
        matrix, b, np.zeros_like(b), diagonal_preconditioner(matrix),
        RESIDUAL_TOLERANCE, MAX_ITERATIONS
    )
    if not residuals[-1] <= RESIDUAL_TOLERANCE:
        raise RuntimeError(f"Порог невязки не достигнут: {residuals[-1]:.8e}")
    print(f"H1, N=128: {len(residuals) - 1} итераций, невязка {residuals[-1]:.8e}")

    x_nodes, y_nodes, temperature = temperature_field(grid, solution)
    flux_x, flux_y = heat_flux(x_nodes, y_nodes, temperature)
    show_maximum(x_nodes, y_nodes, temperature)
    show_flux_samples(x_nodes, y_nodes, temperature, flux_x, flux_y)
    path = Path(__file__).with_name("heat_fields_N128.pdf")
    plot_fields(x_nodes, y_nodes, temperature, flux_x, flux_y, path)
    print(f"Карта температуры и потока: {path.name}")


if __name__ == "__main__":
    main()
