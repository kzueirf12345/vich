from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm

from src.CreateSLAE import Grid, GetSLAE
from src.cholesky import cholesky


def show_dimensions(matrix: csr_matrix) -> None:
    print(f"Размер матрицы: {matrix.shape[0]} × {matrix.shape[1]}")


def show_nonzero_count(matrix: csr_matrix) -> None:
    print(f"Число ненулевых элементов: {matrix.nnz}")


def check_row_counts(matrix: csr_matrix, grid: Grid) -> None:
    row_counts = np.diff(matrix.indptr)
    print("Число ненулевых элементов по строкам в порядке узлов сетки:")
    print(row_counts.reshape(grid.ny - 2, grid.nx - 2))
    print(f"В каждой строке не более пяти элементов: {np.all(row_counts <= 5)}")


def plot_sparsity(matrix: csr_matrix, path: Path) -> None:
    figure, axes = plt.subplots(figsize=(4.5, 4.5))
    axes.spy(matrix, markersize=3)
    axes.set_xlabel("Индекс столбца")
    axes.set_ylabel("Индекс строки")
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)
    print(f"Портрет матрицы: {path.name}")


def show_equation(matrix: csr_matrix, b: np.ndarray, grid: Grid) -> None:
    i, j = 3, 3
    row_index = grid.index(i, j)
    row = matrix.getrow(row_index)
    print(f"Строка {row_index}, узел ({i}, {j}):")
    for column, coefficient in zip(row.indices, row.data):
        print(f"  A[{row_index}, {column}] = {coefficient:.6f}")

    terms = [f"{row.data[0]:.6f} u_{row.indices[0]}"]
    for column, coefficient in zip(row.indices[1:], row.data[1:]):
        sign = "+" if coefficient >= 0 else "-"
        terms.append(f"{sign} {abs(coefficient):.6f} u_{column}")
    print(f"{' '.join(terms)} = {b[row_index]:.6f}")


def check_symmetry(matrix: csr_matrix) -> None:
    relative_difference = norm(matrix - matrix.T, "fro") / norm(matrix, "fro")
    print(f"Относительное нарушение симметрии: {relative_difference:.6e}")


def check_diagonal(matrix: csr_matrix) -> None:
    minimum = matrix.diagonal().min()
    print(f"Минимум на диагонали: {minimum:.6f}; все элементы положительны: {minimum > 0}")


def check_quadratic_forms(matrix: csr_matrix) -> None:
    size = matrix.shape[0]
    indices = np.arange(size)
    vectors = (
        ("Постоянный", np.ones(size)),
        ("Знакопеременный", (-1.0) ** indices),
        ("Синусоидальный", np.sin(2 * np.pi * indices / size)),
    )
    for name, vector in vectors:
        value = vector @ (matrix @ vector)
        print(f"{name}: z^T A z = {value:.6f}; положительно: {value > 0}")

# L @ L^T
def check_cholesky(matrix: csr_matrix) -> None:
    try:
        cholesky(matrix.toarray())
    except np.linalg.LinAlgError:
        print("Разложение Холецкого без сдвига не получено")
    else:
        print("Разложение Холецкого без сдвига получено")


def main() -> None:
    grid = Grid(8, 8)
    matrix, b = GetSLAE(grid)
    show_dimensions(matrix)
    show_nonzero_count(matrix)
    check_row_counts(matrix, grid)
    plot_sparsity(matrix, Path(__file__).with_name("matrix_sparsity.pdf"))
    show_equation(matrix, b, grid)
    check_symmetry(matrix)
    check_diagonal(matrix)
    check_quadratic_forms(matrix)
    check_cholesky(matrix)


if __name__ == "__main__":
    main()
