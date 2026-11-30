import numpy as np
from numba import njit
from scipy.sparse import csr_matrix, tril, triu
from scipy.sparse.linalg import spsolve_triangular


def seidel_sweep(
    row_offsets: np.ndarray,
    columns: np.ndarray,
    coefficients: np.ndarray,
    diagonal: np.ndarray,
    b: np.ndarray,
    solution: np.ndarray,
) -> None:
    for row in range(diagonal.size):
        start, end = row_offsets[row], row_offsets[row + 1]
        row_product = coefficients[start:end] @ solution[columns[start:end]]
        solution[row] += (b[row] - row_product) / diagonal[row]


compiled_sweep = njit(seidel_sweep)


def gauss_seidel(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    tolerance: float,
    max_iterations: int,
    *,
    compiled: bool = False,
) -> tuple[np.ndarray, list[float]]:
    diagonal = matrix.diagonal()
    b_norm = np.linalg.norm(b)
    if b_norm == 0 or np.any(diagonal == 0):
        raise ValueError("Для метода нужна ненулевая правая часть и ненулевая диагональ")

    solution = initial_solution.astype(float, copy=True)
    residuals: list[float] = []
    sweep = compiled_sweep if compiled else seidel_sweep
    row_offsets = matrix.indptr
    columns = matrix.indices
    coefficients = matrix.data.astype(float, copy=False)

    for iteration in range(max_iterations + 1):
        residual = b - matrix @ solution
        relative_residual = float(np.linalg.norm(residual) / b_norm)
        residuals.append(relative_residual)
        if relative_residual <= tolerance or iteration == max_iterations:
            break

        sweep(row_offsets, columns, coefficients, diagonal, b, solution)

    return solution, residuals


def gauss_seidel_triangular(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, list[float]]:
    lower = tril(matrix, format="csc")
    upper = triu(matrix, k=1, format="csr")
    b_norm = np.linalg.norm(b)
    if b_norm == 0 or np.any(lower.diagonal() == 0):
        raise ValueError("Для метода нужна ненулевая правая часть и ненулевая диагональ")

    solution = initial_solution.copy()
    residuals: list[float] = []
    for iteration in range(max_iterations + 1):
        residual = b - matrix @ solution
        relative_residual = float(np.linalg.norm(residual) / b_norm)
        residuals.append(relative_residual)
        if relative_residual <= tolerance or iteration == max_iterations:
            break

        solution = spsolve_triangular(lower, b - upper @ solution)

    return solution, residuals
