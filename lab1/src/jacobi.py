import numpy as np
from scipy.sparse import csr_matrix


def jacobi(
    matrix: csr_matrix,
    b: np.ndarray,
    initial_solution: np.ndarray,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, list[float]]:
    diagonal = matrix.diagonal()
    b_norm = np.linalg.norm(b)
    
    if b_norm == 0 or np.any(diagonal == 0):
        raise ValueError("Для метода нужна ненулевая правая часть и ненулевая диагональ")

    solution = initial_solution.copy()
    residuals: list[float] = []
    for iteration in range(max_iterations + 1):
        residual = b - matrix @ solution
        
        relative_residual = float(np.linalg.norm(residual) / b_norm)
        residuals.append(relative_residual)
        
        if relative_residual <= tolerance or iteration == max_iterations:
            break
        
        solution = solution + residual / diagonal

    return solution, residuals
