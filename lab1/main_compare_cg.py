import csv
from functools import partial
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from src.CreateSLAE import Grid, GetSLAE
from src.cg_benchmark import benchmark_cg
from src.preconditioners import diagonal_preconditioner, ssor_preconditioner
from src.test_system import RESIDUAL_TOLERANCE


def plot_residuals(histories: dict[str, list[float]], size: int, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(6, 4))
    for method, residuals in histories.items():
        axes.semilogy(range(len(residuals)), residuals, label=method)
    axes.axhline(RESIDUAL_TOLERANCE, color="gray", linestyle="--", label="Порог")
    axes.set_title(f"H1, N={size}")
    axes.set_xlabel("Номер итерации")
    axes.set_ylabel("Истинная относительная невязка")
    axes.grid(True, which="both", alpha=0.35)
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def plot_iteration_counts(
    grid_sizes: tuple[int, ...], counts: dict[str, list[int]], path: Path
) -> None:
    figure, axes = plt.subplots(figsize=(6, 4))
    for method, iterations in counts.items():
        axes.plot(grid_sizes, iterations, marker="o", label=method)
    axes.set_xticks(grid_sizes)
    axes.set_xlabel("Размер сетки N")
    axes.set_ylabel("Число итераций")
    axes.grid(True, alpha=0.35)
    axes.legend()
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    grid_sizes = (32, 64, 128)
    methods = (
        ("CG", None),
        ("PCG, D", diagonal_preconditioner),
        ("PCG, SSOR", partial(ssor_preconditioner, omega=1.8)),
    )
    directory = Path(__file__).resolve().parent
    counts: dict[str, list[int]] = {method: [] for method, _ in methods}
    rows: list[dict[str, int | float | str | bool]] = []

    for size in grid_sizes:
        matrix, b = GetSLAE(Grid(size, size))
        initial_solution = np.zeros_like(b)
        csr_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
        histories: dict[str, list[float]] = {}
        print(f"H1, N={size}: система {matrix.shape[0]} × {matrix.shape[1]}, "
              f"ненулевых {matrix.nnz}, CSR {csr_bytes} байт")

        for method, prepare in methods:
            _, residuals, setup_time, iteration_time = benchmark_cg(
                matrix, b, initial_solution, prepare
            )
            histories[method] = residuals
            iterations = len(residuals) - 1
            matvecs = 1 + 2 * iterations
            residual = residuals[-1]
            converged = residual <= RESIDUAL_TOLERANCE
            counts[method].append(iterations)
            rows.append({
                "grid_size": size,
                "system_size": matrix.shape[0],
                "nnz": matrix.nnz,
                "method": method,
                "iterations": iterations,
                "matvecs": matvecs,
                "setup_time_s": setup_time,
                "iteration_time_s": iteration_time,
                "residual_tolerance": RESIDUAL_TOLERANCE,
                "true_relative_residual": residual,
                "csr_bytes": csr_bytes,
                "converged": converged,
            })
            print(f"  {method}: итерации {iterations}, умножения Ax {matvecs}, "
                  f"подготовка {setup_time:.8f} с, итерации {iteration_time:.6f} с, "
                  f"невязка {residual:.8e}, порог достигнут: {'да' if converged else 'нет'}")

        plot_residuals(histories, size, directory / f"cg_comparison_residuals_N{size}.pdf")

    plot_iteration_counts(grid_sizes, counts, directory / "cg_comparison_iterations.pdf")
    with (directory / "cg_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
