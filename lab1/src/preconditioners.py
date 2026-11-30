from collections.abc import Callable

import numpy as np
from scipy.sparse import csr_matrix


def diagonal_preconditioner(matrix: csr_matrix) -> Callable[[np.ndarray], np.ndarray]:
    diagonal = matrix.diagonal()
    if not np.all(np.isfinite(diagonal) & (diagonal > 0)):
        raise ValueError("Диагональ предобуславливателя должна быть конечной и положительной")

    def apply(residual: np.ndarray) -> np.ndarray:
        return residual / diagonal

    return apply
