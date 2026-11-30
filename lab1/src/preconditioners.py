from collections.abc import Callable

import numpy as np
from scipy.sparse import csr_matrix, tril
from scipy.sparse.linalg import spsolve_triangular


def diagonal_preconditioner(matrix: csr_matrix) -> Callable[[np.ndarray], np.ndarray]:
    diagonal = matrix.diagonal()
    if not np.all(np.isfinite(diagonal) & (diagonal > 0)):
        raise ValueError("Диагональ предобуславливателя должна быть конечной и положительной")

    def apply(residual: np.ndarray) -> np.ndarray:
        return residual / diagonal

    return apply


def ssor_preconditioner(
    matrix: csr_matrix, omega: float
) -> Callable[[np.ndarray], np.ndarray]:
    if not 0 < omega < 2:
        raise ValueError("Параметр SSOR должен лежать в интервале (0, 2)")

    diagonal = matrix.diagonal()
    if not np.all(np.isfinite(diagonal) & (diagonal > 0)):
        raise ValueError("Диагональ предобуславливателя должна быть конечной и положительной")

    lower = omega * tril(matrix, k=-1, format="csc")
    lower.setdiag(diagonal)
    lower.sort_indices()
    upper = lower.T.tocsc()
    scale = omega * (2 - omega)

    def apply(residual: np.ndarray) -> np.ndarray:
        intermediate = spsolve_triangular(lower, residual, lower=True)
        solution = spsolve_triangular(upper, diagonal * intermediate, lower=False)
        return scale * solution

    return apply
