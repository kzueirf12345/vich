import numpy as np

from scalar_methods import bisection, newton_scalar


def square_minus_two(x):
    return x*x - 2


def main():
    tolerance = 1e-8
    results = {
        "Дихотомия": bisection(square_minus_two, 1, 2, xtol=tolerance),
        "Метод Ньютона": newton_scalar(square_minus_two, lambda x: 2*x, 2,
                                       bracket=(1, 2), m1=2, M2=2, xtol=tolerance,
                                       admissible=lambda x: 1 <= x <= 2),
    }
    for name, result in results.items():
        error = abs(result.root - np.sqrt(2))
        assert result.converged and error <= tolerance
        for row in result.history:
            for key in ("bound", "b_res", "b_newton"):
                bound = row.get(key, np.nan)
                if np.isfinite(bound):
                    assert abs(row["x"] - np.sqrt(2)) <= bound + 2*np.spacing(row["x"])
        print(f"{name}: x = {result.root:.12f}, ошибка {error:.3g}, "
              f"шагов {result.iterations}, вызовов {result.function_calls}.")
        for key in ("bound", "b_res", "b_newton"):
            if key in result.history[-1]:
                print(f"  {key} = {result.history[-1][key]:.4g}")
    rejected = bisection(square_minus_two, 2, 3, xtol=tolerance)
    assert not rejected.converged and rejected.iterations == 0
    print(f"[2, 3]: {rejected.reason}.")


if __name__ == "__main__":
    main()
