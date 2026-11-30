import numpy as np


def cholesky(matrix: np.ndarray) -> np.ndarray:
    size = matrix.shape[0]
    lower = np.zeros((size, size))

    #enumerate lower part with diag
    for row in range(size):
        for column in range(row + 1):
            known_sum = lower[row, :column] @ lower[column, :column]
            remainder = matrix[row, column] - known_sum

            if row == column:
                if remainder <= 0:
                    raise np.linalg.LinAlgError("Неположительный остаток на диагонали")
                lower[row, column] = np.sqrt(remainder)
            else:
                lower[row, column] = remainder / lower[column, column]

    return lower
