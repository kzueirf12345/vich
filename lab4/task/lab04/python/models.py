"""Готовые физические модели и проверки для лабораторной работы 4.

Функции выполнения шага, реализуемые студентами, находятся в starter_lab04.py.
Время измеряется в секундах. Столбцы массивов решений соответствуют времени.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

G_ACCEL = 9.81
FAMILY_NAMES = {"thermal": "теплообмен", "pendulum": "маятник",
                "reaction": "реакция", "fall": "падение"}
DATA_PATH = Path(__file__).with_name("variants.csv")


@dataclass
class Model:
    variant: int
    family: str
    parameters: dict
    fun: Callable
    jac: Callable
    y0: np.ndarray
    scales: np.ndarray
    final_time: float
    base_steps: int
    reference: Callable
    labels: tuple[str, ...]
    reference_gap: float = 0.0
    linear_fun: Callable | None = None
    linear_reference: Callable | None = None
    event: Callable | None = None
    event_time: float | None = None
    info: dict = field(default_factory=dict)


def read_variants(path=DATA_PATH):
    """Чтение всех строк CSV. Пустые ячейки не являются параметрами модели."""
    result = {}
    with open(path, encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            number = int(row.pop("variant"))
            family = row.pop("family")
            if None in row:
                raise ValueError(f"Лишние столбцы CSV в варианте {number}")
            pars = {key: float(value) for key, value in row.items() if value}
            if number in result:
                raise ValueError(f"Повтор номера {number}")
            result[number] = (family, pars)
    if set(result) != set(range(1, 33)):
        raise ValueError("Требуются варианты с номерами 1–32")
    return result


def next_power_of_two(number):
    return 1 << int(np.ceil(np.log2(max(1.0, float(number)))))


def scaled_error(values, reference, scales):
    values = np.asarray(values, dtype=float)
    reference = np.asarray(reference, dtype=float)
    return float(np.max(np.abs(values - reference) / np.asarray(scales)[:, None]))


def _check_solution(sol, label):
    if not sol.success:
        raise RuntimeError(f"{label}: {sol.message}")
    if not np.all(np.isfinite(sol.y)):
        raise FloatingPointError(f"{label}: получены нечисловые значения")


def build_model(number, records=None):
    """Сформировать один вариант. Функция контрольного решения возвращает массив формы (m, len(t))."""
    if records is None:
        records = read_variants()
    if number not in records:
        raise ValueError("Номер варианта должен быть от 1 до 32")
    family, p = records[number]
    if not p or not all(np.isfinite(v) and v > 0 for v in p.values()):
        raise ValueError(f"Вариант {number}: параметры должны быть положительными")

    if family == "pendulum":
        length, zeta, angle = p["l_m"], p["zeta"], p["theta0_rad"]
        if not (0 < zeta < 1 and 0 < angle < np.pi / 2):
            raise ValueError("Для маятника требуются 0 < zeta < 1 и 0 < theta0 < pi/2")
        omega0 = np.sqrt(G_ACCEL / length)
        y0 = np.array([angle, 0.0])
        scales = np.array([angle, omega0 * angle])
        final = 20.0 / omega0

        def fun(t, y):
            return np.array([y[1], -2 * zeta * omega0 * y[1]
                             - omega0**2 * np.sin(y[0])])

        def jac(t, y):
            return np.array([[0.0, 1.0],
                             [-omega0**2 * np.cos(y[0]), -2 * zeta * omega0]])

        matrix = np.array([[0.0, 1.0], [-omega0**2, -2 * zeta * omega0]])

        def linear_reference(t):
            t = np.atleast_1d(t).astype(float)
            omega_d = omega0 * np.sqrt(1 - zeta**2)
            decay = np.exp(-zeta * omega0 * t)
            theta = angle * decay * (np.cos(omega_d * t)
                     + zeta * omega0 / omega_d * np.sin(omega_d * t))
            velocity = -angle * omega0**2 / omega_d * decay * np.sin(omega_d * t)
            return np.vstack([theta, velocity])

        # Независимая проверка контрольного численного решения полной нелинейной модели.
        reference_a = solve_ivp(fun, (0, final), y0, method="RK45",
                                rtol=2e-13, atol=2e-15 * scales, dense_output=True)
        reference_b = solve_ivp(fun, (0, final), y0, method="Radau", jac=jac,
                                rtol=2e-13, atol=2e-15 * scales, dense_output=True)
        _check_solution(reference_a, "Контрольное решение методом RK45")
        _check_solution(reference_b, "Независимая проверка методом Радау")
        probe = np.linspace(0, final, 4097)
        gap = scaled_error(reference_a.sol(probe), reference_b.sol(probe), scales)
        if gap > 5e-11:
            raise RuntimeError(f"Расхождение контрольных решений превышает заданную границу: {gap:.3e}")
        base = next_power_of_two(20 / zeta)
        return Model(number, family, p, fun, jac, y0, scales, final, base,
                     reference_a.sol, ("theta, rad", "omega, rad/s"), gap,
                     lambda t, y: matrix @ y, linear_reference,
                     info={"omega0": omega0, "euler_h_bound": 2 * zeta / omega0})

    if family == "thermal":
        C1, C2 = p["C1_J_per_K"], p["C2_J_per_K"]
        H1, H2, conductance = p["H1_W_per_K"], p["H2_W_per_K"], p["G_W_per_K"]
        delta = p["delta_T_K"]
        matrix = np.array([[-(H1 + conductance) / C1, conductance / C1],
                           [conductance / C2, -(H2 + conductance) / C2]])
        a, b, c, d = matrix.ravel()
        disc = np.sqrt((a - d)**2 + 4 * b * c)
        slow = (a + d + disc) / 2
        fast = (a + d - disc) / 2
        if not fast < slow < 0:
            raise ValueError("Тепловая матрица должна иметь два отрицательных корня")

        def reference(t):
            t = np.atleast_1d(t).astype(float)
            es, ef = np.exp(slow * t), np.exp(fast * t)
            x1 = delta * ((a - fast) * es + (slow - a) * ef) / (slow - fast)
            x2 = delta * c * (es - ef) / (slow - fast)
            return np.vstack([x1, x2])

        final = 5 / abs(slow)
        base = next_power_of_two(max(64, 4 * final * abs(fast)))
        return Model(number, family, p, lambda t, y: matrix @ y,
                     lambda t, y: matrix, np.array([delta, 0.0]),
                     np.array([delta, delta]), final, base, reference,
                     ("T₁ − Tₐ, К", "T₂ − Tₐ, К"),
                     info={"eigenvalues": [slow, fast], "euler_h_bound": 2 / abs(fast)})

    if family == "reaction":
        k1, k2, total = p["k1_per_s"], p["k2_per_s"], p["C0_mmol_per_L"]
        matrix = np.array([[-k1, 0, 0], [k1, -k2, 0], [0, k2, 0]], dtype=float)

        def reference(t):
            t = np.atleast_1d(t).astype(float)
            a = total * np.exp(-k1 * t)
            if k1 == k2:
                b = total * k1 * t * np.exp(-k1 * t)
            else:
                # expm1 избегает вычитания близких экспонент.
                b = a * k1 * (-np.expm1(-(k2 - k1) * t)) / (k2 - k1)
            return np.vstack([a, b, total - a - b])

        final = 5 / min(k1, k2)
        base = next_power_of_two(max(64, 4 * final * max(k1, k2)))
        return Model(number, family, p, lambda t, y: matrix @ y,
                     lambda t, y: matrix, np.array([total, 0., 0.]),
                     np.full(3, total), final, base, reference,
                     ("a, mmol/L", "b, mmol/L", "c, mmol/L"),
                     info={"euler_h_bound": 2 / max(k1, k2)})

    if family == "fall":
        height, beta = p["H_m"], p["beta_per_m"]
        speed = np.sqrt(G_ACCEL / beta)
        tau = 1 / np.sqrt(G_ACCEL * beta)
        # arcosh(exp(s)) = s + log(1 + sqrt(1 - exp(-2s))).
        s = beta * height
        impact = tau * (s + np.log1p(np.sqrt(-np.expm1(-2 * s))))

        def reference(t):
            t = np.atleast_1d(t).astype(float)
            arg = t / tau
            log_cosh = np.logaddexp(arg, -arg) - np.log(2.0)
            return np.vstack([height - log_cosh / beta, speed * np.tanh(arg)])

        def fun(t, y):
            return np.array([-y[1], G_ACCEL - beta * y[1] * abs(y[1])])

        def jac(t, y):
            return np.array([[0.0, -1.0], [0.0, -2 * beta * abs(y[1])]])

        def ground(t, y):
            return y[0]
        ground.terminal = True
        ground.direction = -1
        final = 0.8 * impact
        base = next_power_of_two(max(32, 10 * final / tau))
        return Model(number, family, p, fun, jac, np.array([height, 0.]),
                     np.array([height, speed]), final, base, reference,
                     ("z, m", "v, m/s"), event=ground, event_time=impact,
                     info={"terminal_speed": speed, "tau": tau,
                           "euler_h_bound": tau})
    raise ValueError(f"Неизвестная модель: {family}")


def physical_diagnostic(model, values):
    """Показатель для графика и численные нарушения физического ограничения.

    Убывание энергии на каждом шаге явного метода Эйлера не гарантируется даже при
    устойчивом шаге. Поэтому нарушение возвращается как измеряемая величина.
    """
    y = np.asarray(values)
    p = model.parameters
    if model.family == "pendulum":
        omega0 = model.info["omega0"]
        quantity = 0.5 * (y[1] / omega0)**2 + 1 - np.cos(y[0])
        quantity = quantity / (1 - np.cos(model.y0[0]))
        return quantity, "E / E(0)", float(max(0, np.max(np.diff(quantity))))
    if model.family == "thermal":
        heat = p["C1_J_per_K"] * y[0] + p["C2_J_per_K"] * y[1]
        quantity = heat / (p["C1_J_per_K"] * p["delta_T_K"])
        violation = max(0., -float(np.min(y)) / p["delta_T_K"],
                        float(np.max(np.diff(quantity))))
        return quantity, "U / U(0)", violation
    if model.family == "reaction":
        quantity = np.sum(y, axis=0) / p["C0_mmol_per_L"] - 1
        violation = max(float(np.max(abs(quantity))),
                        max(0., -float(np.min(y)) / p["C0_mmol_per_L"]))
        return quantity, "(a+b+c)/C0 - 1", violation
    energy = 0.5 * y[1]**2 + G_ACCEL * y[0]
    quantity = energy / (G_ACCEL * p["H_m"])
    violation = max(0., float(np.max(np.diff(quantity))),
                    -float(np.min(y[0])) / p["H_m"],
                    -float(np.min(y[1])) / model.info["terminal_speed"])
    return quantity, "E / E(0)", violation


def adaptive_run(model, rtol=1e-7, method="RK45", with_event=False):
    if with_event and (model.event is None or model.event_time is None):
        raise ValueError("Для этой модели событие не задано")
    final = 1.2 * model.event_time if with_event else model.final_time
    options = {"method": method, "rtol": rtol,
               "atol": 1e-3 * rtol * model.scales, "dense_output": True}
    if method == "Radau":
        options["jac"] = model.jac
    if with_event:
        options["events"] = model.event
    sol = solve_ivp(model.fun, (0, final), model.y0, **options)
    _check_solution(sol, method)
    if with_event and len(sol.t_events[0]) != 1:
        raise RuntimeError("Библиотечная функция не обнаружила единственное событие удара")
    return sol


def stiff_test():
    """Общая проверка для жёсткой системы. Не использует функции, реализуемые студентами."""
    kappa = 100.0
    matrix = np.array([[-1., 0.], [kappa, -kappa]])
    grid = np.unique(np.r_[np.linspace(0, 5, 501), np.linspace(0, .2, 201)])
    exact = np.vstack([np.exp(-grid), kappa / (kappa - 1)
                       * (np.exp(-grid) - np.exp(-kappa * grid))])
    results = {}
    for method in ("RK45", "Radau"):
        kwargs = {"jac": matrix} if method == "Radau" else {}
        sol = solve_ivp(lambda t, y: matrix @ y, (0, 5), [1., 0.],
                        method=method, rtol=1e-7, atol=1e-10,
                        dense_output=True, **kwargs)
        _check_solution(sol, f"Жёсткий тест {method}")
        error = scaled_error(sol.sol(grid), exact, np.ones(2))
        if error > 3e-6:
            raise RuntimeError(f"Погрешность жёсткого теста {method}: {error}")
        results[method] = {"solution": sol, "error": error,
                           "n_steps": len(sol.t) - 1, "nfev": sol.nfev,
                           "njev": sol.njev, "nlu": sol.nlu}
    return grid, exact, results


def check_data():
    """Проверить 32 варианта, контрольные решения, физические ограничения и события."""
    records = read_variants()
    rows = []
    for number in range(1, 33):
        model = build_model(number, records)
        if scaled_error(model.y0[:, None], model.reference([0.]), model.scales) > 1e-12:
            raise AssertionError(f"Контрольное решение не удовлетворяет начальным условиям: {number}")
        sol = adaptive_run(model)
        grid = np.linspace(0, model.final_time, 1025)
        error = scaled_error(sol.sol(grid), model.reference(grid), model.scales)
        if error > 3e-6:
            raise AssertionError(f"Вариант {number}: погрешность {error:.3e}")
        _, _, violation = physical_diagnostic(model, sol.sol(grid))
        if violation > 3e-6:
            raise AssertionError(f"Вариант {number}: физическая проверка {violation:.3e}")
        event_error = np.nan
        if model.event is not None:
            event_sol = adaptive_run(model, with_event=True)
            event_error = abs(event_sol.t_events[0][0] / model.event_time - 1)
            if event_error > 3e-6:
                raise AssertionError(f"Вариант {number}: погрешность времени удара")
        rows.append({"variant": number, "family": model.family,
                     "N0": model.base_steps, "error": error,
                     "reference_gap": model.reference_gap,
                     "physical_violation": violation, "event_error": event_error})
        print(f"{number:2d} {FAMILY_NAMES[model.family]}: N0={model.base_steps}, "
              f"погрешность={error:.3e}, нарушение ограничений={violation:.3e}")
    stiff_test()
    print("Проверены все 32 варианта и общий тест жёсткости. Собственные методы не вызывались.")
    return rows
