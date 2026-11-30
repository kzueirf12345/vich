from dataclasses import dataclass, field

import numpy as np


@dataclass
class ScalarResult:
    root: float
    converged: bool
    reason: str
    iterations: int
    function_calls: int
    history: list[dict] = field(default_factory=list)


def evaluate(function, x):
    try:
        return function(x)
    except (ArithmeticError, ValueError):
        return np.nan


def bisection(f, left, right, *, xtol, maxiter=80):
    history = []
    calls = 0
    if not np.all(np.isfinite([left, right, xtol])) or left >= right or xtol <= 0 or maxiter < 0:
        return ScalarResult(np.nan, False, "Некорректные параметры дихотомии", 0, calls)

    for x in (left, right):
        fx = evaluate(f, x)
        calls += 1
        if not np.isfinite(fx):
            return ScalarResult(x, False, "Неконечное значение на границе", 0, calls)
        if fx == 0:
            history.append(dict(iteration=0, x=x, fx=fx, bound=0.0))
            return ScalarResult(x, True, "Корень на границе", 0, calls, history)
        if x == left:
            left_sign = np.signbit(fx)
    if left_sign == np.signbit(fx):
        return ScalarResult(np.nan, False, "Нет изменения знака на отрезке", 0, calls)

    for k in range(maxiter + 1):
        bound = right / 2 - left / 2
        x = left / 2 + right / 2
        fx = evaluate(f, x)
        calls += 1
        history.append(dict(iteration=k, x=x, fx=fx, bound=bound))
        if not np.isfinite(fx):
            return ScalarResult(x, False, "Неконечное значение функции", k, calls, history)
        if fx == 0 or bound <= xtol:
            reason = "Нулевая невязка" if fx == 0 else "Достигнута требуемая полудлина"
            return ScalarResult(x, True, reason, k, calls, history)
        if left_sign == np.signbit(fx):
            left = x
        else:
            right = x
    return ScalarResult(x, False, "Достигнут предел делений", k, calls, history)


def newton_scalar(f, df, x0, *, bracket, m1, M2, xtol, admissible, maxiter=60):
    left, right = bracket
    x = x0
    history = []
    calls = 0
    if (not np.all(np.isfinite([left, right, m1, M2, xtol])) or left >= right
            or m1 <= 0 or M2 < 0 or xtol <= 0 or maxiter < 0):
        return ScalarResult(x, False, "Некорректные параметры метода Ньютона", 0, calls)
    if not np.isfinite(x) or not admissible(x):
        return ScalarResult(x, False, "Недопустимое начальное приближение", 0, calls)

    step = b_newton = asymptotic = np.nan
    fx = evaluate(f, x)
    calls += 1
    for k in range(maxiter + 1):
        if not np.isfinite(fx):
            return ScalarResult(x, False, "Неконечная невязка", k, calls, history)
        b_res = abs(fx) / m1 if left <= x <= right else np.nan
        history.append(dict(iteration=k, x=x, fx=fx, step=step, b_res=b_res,
                            b_newton=b_newton, e_asymptotic=asymptotic))
        if b_res <= xtol or b_newton <= xtol:
            return ScalarResult(x, True, "Достигнута гарантированная точность", k, calls, history)
        if k == maxiter:
            return ScalarResult(x, False, "Достигнут предел итераций", k, calls, history)

        derivative = evaluate(df, x)
        if not np.isfinite(derivative) or derivative == 0:
            return ScalarResult(x, False, "Нулевая или неконечная производная", k, calls, history)
        trial = x - fx / derivative
        if not np.isfinite(trial) or not admissible(trial):
            return ScalarResult(x, False, "Недопустимый полный шаг", k, calls, history)
        trial_fx = evaluate(f, trial)
        calls += 1
        if not np.isfinite(trial_fx):
            return ScalarResult(x, False, "Неконечная пробная невязка", k, calls, history)
        previous_step, step = step, trial - x
        b_newton = np.nan
        if left <= x <= right and left <= trial <= right:
            b_newton = M2 / (2 * m1) * step**2
        asymptotic = np.nan
        if abs(previous_step) > abs(np.spacing(x)) and abs(step) > abs(np.spacing(trial)):
            asymptotic = abs(step) * (step / previous_step)**2
        x, fx = trial, trial_fx
