"""Physical models and library references for laboratory 3.

The independent algorithms belong in starter_lab03.py.  Coordinates passed
to F and J have the units documented in each model and in the assignment.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import root, root_scalar

EPS0 = 8.8541878128e-12       # F/m
KB = 1.380649e-23            # J/K
QE = 1.602176634e-19         # C
SIGMA = 5.670374419e-8       # W/(m^2 K^4)
TA = 293.15                  # K
AREA1, AREA2 = 0.010, 0.008  # m^2
EMISSIVITY1, EMISSIVITY2 = 0.8, 0.7
RAD1 = EMISSIVITY1 * SIGMA * AREA1
RAD2 = EMISSIVITY2 * SIGMA * AREA2
IS1, IS2 = 1e-10, 3e-10      # A
A1, A2 = 1.8 * KB * 300.0 / QE, 1.6 * KB * 300.0 / QE  # V


def fourth_difference(t, ambient=TA):
    """T^4-Ta^4, factored to reduce cancellation near ambient temperature."""
    return (t - ambient) * (t + ambient) * (t*t + ambient*ambient)


@dataclass(frozen=True)
class Model:
    variant: int
    family: str
    local_id: int
    p: dict[str, float]

    def scalar(self, x: float) -> float:
        p = self.p
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.family == "actuator":
                return float(x*(1-x)**2 - p["lambda1"])
            if self.family == "diode":
                return float((x-p["U_V"])/p["R1_Ohm"] + IS1*np.expm1(x/A1))
            if self.family == "hydraulic":
                return float(p["r1"]*x + (p["a"]+p["k1"])*x*x-p["delta"])
            return float(p["H1_WK"]*(x-TA)+RAD1*fourth_difference(x)-p["P1_W"])

    def scalar_derivative(self, x: float) -> float:
        p = self.p
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.family == "actuator":
                return float(1-4*x+3*x*x)
            if self.family == "diode":
                return float(1/p["R1_Ohm"]+(IS1/A1)*np.exp(x/A1))
            if self.family == "hydraulic":
                return float(p["r1"]+2*(p["a"]+p["k1"])*x)
            return float(p["H1_WK"]+4*RAD1*x**3)

    @property
    def bracket(self) -> tuple[float, float]:
        p = self.p
        if self.family == "actuator":
            return 0.0, 0.25
        if self.family == "diode":
            return 0.4, 0.95
        if self.family == "hydraulic":
            return 0.0, float(np.sqrt(p["delta"]/(p["a"]+p["k1"])))
        return TA, TA+p["P1_W"]/p["H1_WK"]

    @property
    def derivative_bounds(self) -> tuple[float, float]:
        """m1 <= abs(f'), abs(f'') <= M2 on the stated scalar bracket."""
        p = self.p
        left, right = self.bracket
        if self.family == "actuator":
            return 0.1875, 4.0
        if self.family == "diode":
            return self.scalar_derivative(left), float(IS1/A1**2*np.exp(right/A1))
        if self.family == "hydraulic":
            return p["r1"], 2*(p["a"]+p["k1"])
        return self.scalar_derivative(left), 12*RAD1*right**2

    @property
    def scalar_scale(self) -> float:
        return 100.0 if self.family == "thermal" else 1.0

    @property
    def scalar_tolerance(self) -> float:
        return 1e-8*self.scalar_scale

    @property
    def scalar_start(self) -> float:
        return self.bracket[0] if self.family == "actuator" else self.bracket[1]

    @property
    def scalar_bad_start(self) -> float:
        if self.family == "actuator":
            return 0.34
        if self.family == "diode":
            return self.p["U_V"]
        if self.family == "hydraulic":
            return 0.0
        return TA+1000.0

    def scalar_admissible(self, x: float) -> bool:
        if not np.isfinite(x):
            return False
        if self.family == "actuator":
            return bool(0 <= x < 1)
        if self.family == "diode":
            return bool(0 <= x <= self.p["U_V"])
        if self.family == "hydraulic":
            return bool(0 <= x <= np.sqrt(3.5/self.p["a"]))
        return bool(x >= TA)

    def F(self, x) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        u, v = x
        p = self.p
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.family == "actuator":
                k = p["kappa"]
                return np.array([(1+k)*u-k*v-p["lambda1"]/(1-u)**2,
                                 (1+k)*v-k*u-p["lambda2"]/(1-v)**2])
            if self.family == "diode":
                U, R1, R2, Rc = (p[key] for key in ("U_V", "R1_Ohm", "R2_Ohm", "Rc_Ohm"))
                return np.array([(u-U)/R1+IS1*np.expm1(u/A1)+(u-v)/Rc,
                                 (v-U)/R2+IS2*np.expm1(v/A2)+(v-u)/Rc])
            if self.family == "hydraulic":
                common = p["a"]*(u+v)**2-p["delta"]
                return np.array([p["r1"]*u+p["k1"]*u*abs(u)+common,
                                 p["r2"]*v+p["k2"]*v*abs(v)+common])
            return np.array([p["H1_WK"]*(u-TA)+p["K_WK"]*(u-v)+RAD1*fourth_difference(u)-p["P1_W"],
                             p["H2_WK"]*(v-TA)+p["K_WK"]*(v-u)+RAD2*fourth_difference(v)-p["P2_W"]])

    def J(self, x) -> np.ndarray:
        u, v = np.asarray(x, dtype=float)
        p = self.p
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            if self.family == "actuator":
                k = p["kappa"]
                return np.array([[1+k-2*p["lambda1"]/(1-u)**3, -k],
                                 [-k, 1+k-2*p["lambda2"]/(1-v)**3]])
            if self.family == "diode":
                R1, R2, Rc = (p[key] for key in ("R1_Ohm", "R2_Ohm", "Rc_Ohm"))
                return np.array([[1/R1+1/Rc+(IS1/A1)*np.exp(u/A1), -1/Rc],
                                 [-1/Rc, 1/R2+1/Rc+(IS2/A2)*np.exp(v/A2)]])
            if self.family == "hydraulic":
                c = 2*p["a"]*(u+v)
                return np.array([[p["r1"]+2*p["k1"]*abs(u)+c, c],
                                 [c, p["r2"]+2*p["k2"]*abs(v)+c]])
            return np.array([[p["H1_WK"]+p["K_WK"]+4*RAD1*u**3, -p["K_WK"]],
                             [-p["K_WK"], p["H2_WK"]+p["K_WK"]+4*RAD2*v**3]])

    def admissible(self, x) -> bool:
        x = np.asarray(x, dtype=float)
        if x.shape != (2,) or not np.all(np.isfinite(x)):
            return False
        if self.family == "actuator":
            return bool(np.all((x >= 0) & (x < 1)))
        if self.family == "diode":
            return bool(np.all((x >= 0) & (x <= self.p["U_V"])))
        if self.family == "hydraulic":
            return bool(np.all(x >= 0) and 3.5-self.p["a"]*np.sum(x)**2 >= 0)
        return bool(np.all(x >= TA))

    @property
    def variable_scale(self) -> np.ndarray:
        """One coordinate unit, except a 100 K characteristic temperature."""
        return np.full(2, 100.0 if self.family == "thermal" else 1.0)

    @property
    def residual_scale(self) -> np.ndarray:
        p = self.p
        if self.family == "actuator":
            return np.array([p["lambda1"], p["lambda2"]])
        if self.family == "diode":
            return np.array([p["U_V"]/p["R1_Ohm"], p["U_V"]/p["R2_Ohm"]])
        if self.family == "hydraulic":
            return np.full(2, p["delta"])
        return np.full(2, p["P1_W"]+p["P2_W"])

    @property
    def good_start(self) -> np.ndarray:
        return {
            "actuator": np.array([0.0, 0.0]),
            "diode": np.array([0.7, 0.6]),
            "hydraulic": np.array([1.0, 1.0]),
            "thermal": np.array([TA, TA]),
        }[self.family]

    @property
    def bad_start(self) -> np.ndarray:
        p = self.p
        if self.family == "actuator":
            return np.full(2, p["bad_t"])
        if self.family == "diode":
            return np.full(2, p["U_V"])
        if self.family == "hydraulic":
            return np.zeros(2)
        return np.full(2, TA+1000.0)

    def scaled_F(self, x) -> np.ndarray:
        return self.F(x)/self.residual_scale

    def scaled_J(self, x) -> np.ndarray:
        return self.J(x)*self.variable_scale[None, :]/self.residual_scale[:, None]

    def scalar_reference(self) -> float:
        left, right = self.bracket
        result = root_scalar(self.scalar, bracket=(left, right), method="brentq",
                             xtol=5e-14*self.scalar_scale,
                             rtol=4*np.finfo(float).eps, maxiter=200)
        if not result.converged or not self.scalar_admissible(result.root):
            raise RuntimeError(f"Scalar reference failed for variant {self.variant}")
        return float(result.root)

    def reference(self) -> np.ndarray:
        sx = self.variable_scale
        result = root(lambda y: self.scaled_F(y*sx), self.good_start/sx,
                      jac=lambda y: self.scaled_J(y*sx), method="hybr",
                      options={"xtol": 1e-11, "maxfev": 500})
        x = result.x*sx
        residual = np.linalg.norm(self.scaled_F(x), ord=np.inf)
        if not result.success or not self.admissible(x) or residual > 1e-9:
            raise RuntimeError(f"System reference failed for variant {self.variant}: {result.message}")
        if self.family == "actuator" and np.max(x) > 0.25:
            raise RuntimeError("The reference must be on the low-displacement branch")
        return x

    def physical(self, x) -> dict[str, float]:
        """Convert the computed state into dimensional physical quantities."""
        u, v = np.asarray(x, dtype=float)
        p = self.p
        if self.family == "actuator":
            factor = 2*1.0*(3e-6)**3/(EPS0*(200e-6)**2)
            return {"x1_m": 3e-6*u, "x2_m": 3e-6*v,
                    "U1_V": float(np.sqrt(factor*p["lambda1"])),
                    "U2_V": float(np.sqrt(factor*p["lambda2"]))}
        if self.family == "diode":
            return {"V1_V": u, "V2_V": v, "I1_A": float(IS1*np.expm1(u/A1)),
                    "I2_A": float(IS2*np.expm1(v/A2)), "Ic_A": (u-v)/p["Rc_Ohm"]}
        if self.family == "hydraulic":
            return {"Q1_Lmin": u, "Q2_Lmin": v, "Q_total_Lmin": u+v,
                    "Q1_m3s": u/60000, "Q2_m3s": v/60000,
                    "pump_pressure_Pa": 1e5*(3.5-p["a"]*(u+v)**2)}
        return {"T1_K": u, "T2_K": v, "heat_1_to_2_W": p["K_WK"]*(u-v)}


def load_models(path=None) -> dict[int, Model]:
    filename = Path(path) if path else Path(__file__).with_name("variants.csv")
    models = {}
    with filename.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            number, local_id = int(row.pop("variant")), int(row.pop("local_id"))
            family = row.pop("family")
            params = {key: float(value) for key, value in row.items() if value != ""}
            for key in ("R1", "R2", "Rc"):
                if key+"_kOhm" in params:
                    params[key+"_Ohm"] = 1000*params[key+"_kOhm"]
            if number in models:
                raise ValueError(f"Repeated variant {number}")
            models[number] = Model(number, family, local_id, params)
    if set(models) != set(range(1, 33)):
        raise ValueError("The table must contain variants 1 through 32 exactly once")
    return models
