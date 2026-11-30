import numpy as np
from numba import njit
from scipy.sparse import csr_matrix


@njit
def sor_sweep(
    row_offsets: np.ndarray,
    columns: np.ndarray,
    coefficients: np.ndarray,
    diagonal: np.ndarray,
    b: np.ndarray,
    solution: np.ndarray,
    omega: float,
) -> None:
    for row in range(diagonal.size):
        start, end = row_offsets[row], row_offsets[row + 1]
        row_product = coefficients[start:end] @ solution[columns[start:end]]
        correction = (b[row] - row_product) / diagonal[row]
        solution[row] += omega * correction


def sor(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    omega: float,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, list[float]]:
    if not 0 < omega < 2:
        raise ValueError("Параметр релаксации должен лежать в интервале (0, 2)")
    if max_iterations < 0:
        raise ValueError("Лимит итераций не может быть отрицательным")

    diagonal = matrix.diagonal()
    b_norm = np.linalg.norm(b)
    if b_norm == 0 or np.any(diagonal == 0):
        raise ValueError("Нужны ненулевая правая часть и ненулевая диагональ")

    solution = initial_solution.astype(float, copy=True)
    row_offsets = matrix.indptr
    columns = matrix.indices
    coefficients = matrix.data.astype(float, copy=False)
    residuals: list[float] = []
    for iteration in range(max_iterations + 1):
        residual = b - matrix @ solution
        relative_residual = float(np.linalg.norm(residual) / b_norm)
        residuals.append(relative_residual)
        if relative_residual <= tolerance or iteration == max_iterations:
            break

        sor_sweep(row_offsets, columns, coefficients, diagonal, b, solution, omega)

    return solution, residuals
