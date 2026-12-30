"""Runtime ctypes GIL-free loader for the native C++17 Lost-Sales MDP core."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from . import _ref
from .build_cpp import library_path

_LIB = None
CPP_AVAILABLE = False

MODE_BS = 0
MODE_CBS = 1
MODE_COP = 2
MODE_AFFINE = 3
MODE_TBS = 4
MODE_DP = 5


def _load_library():
    global _LIB, CPP_AVAILABLE
    p: Path = library_path()
    if not p.exists():
        return None
    try:
        lib = ctypes.CDLL(str(p))
    except OSError:
        return None

    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_f64_p = ctypes.POINTER(ctypes.c_double)

    lib.ls_solve_exact_dp.argtypes = [
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_f64_p, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_double,
        c_f64_p, c_i32_p, c_i32_p,
    ]
    lib.ls_solve_exact_dp.restype = ctypes.c_int32

    lib.ls_eval_policy_crn.argtypes = [
        c_i32_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, c_f64_p,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, c_i32_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p, c_f64_p,
    ]
    lib.ls_eval_policy_crn.restype = ctypes.c_int32

    _LIB = lib
    CPP_AVAILABLE = True
    return lib


_load_library()


def active_backend() -> str:
    return "cpp17" if CPP_AVAILABLE else "python"


def _i32p(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_int32)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _f64p(arr: np.ndarray | None):
    if arr is None or arr.size == 0:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def solve_exact_dp(
    lead_time: int,
    max_i: int,
    max_q: int,
    dem_pmf: np.ndarray,
    h_cost: float = 1.0,
    p_cost: float = 9.0,
    max_iters: int = 400,
    tol: float = 1e-6,
    force_ref: bool = False,
) -> dict:
    pmf = np.ascontiguousarray(dem_pmf, dtype=np.float64)
    if force_ref or not CPP_AVAILABLE:
        return _ref.solve_exact_dp(lead_time, max_i, max_q, pmf, h_cost, p_cost, max_iters, tol)
    ni = max_i + 1
    nq = max_q + 1
    n_states = ni if lead_time == 1 else (ni * nq if lead_time == 2 else ni * nq * nq)
    pol = np.zeros(n_states, dtype=np.int32)
    avg_c = ctypes.c_double()
    iters = ctypes.c_int32()
    rc = _LIB.ls_solve_exact_dp(
        int(lead_time), int(max_i), int(max_q), _f64p(pmf), int(pmf.size),
        float(h_cost), float(p_cost), int(max_iters), float(tol),
        ctypes.byref(avg_c), ctypes.byref(iters), _i32p(pol),
    )
    if rc != 0:
        raise RuntimeError(f"ls_solve_exact_dp failed: {rc}")
    return {"avg_cost": float(avg_c.value), "iters": int(iters.value), "policy": pol, "n_states": n_states}


def eval_policy_crn(
    dem: np.ndarray,
    lead_time: int,
    h_cost: float = 1.0,
    p_cost: float = 9.0,
    mode: int = MODE_CBS,
    param_s: float = 15.0,
    param_r: float = 5.0,
    affine_w: np.ndarray | None = None,
    exp_premium: float = 2.0,
    fixed_dual_cost: float = 0.0,
    burn_in: int = 200,
    max_i: int = 0,
    max_q: int = 0,
    dp_policy: np.ndarray | None = None,
    force_ref: bool = False,
) -> dict:
    d_arr = np.ascontiguousarray(dem, dtype=np.int32)
    aw = np.ascontiguousarray(affine_w, dtype=np.float64) if affine_w is not None else None
    dp = np.ascontiguousarray(dp_policy, dtype=np.int32) if dp_policy is not None else None
    if force_ref or not CPP_AVAILABLE:
        return _ref.eval_policy_crn(
            d_arr, lead_time, h_cost, p_cost, mode, param_s, param_r, aw,
            exp_premium, fixed_dual_cost, burn_in, max_i, max_q, dp,
        )
    ac, hc, lc, ec, fr, sp = (ctypes.c_double() for _ in range(6))
    rc = _LIB.ls_eval_policy_crn(
        _i32p(d_arr), int(d_arr.size), int(burn_in), int(lead_time),
        float(h_cost), float(p_cost), int(mode), float(param_s), float(param_r), _f64p(aw),
        float(exp_premium), float(fixed_dual_cost), int(max_i), int(max_q), _i32p(dp),
        ctypes.byref(ac), ctypes.byref(hc), ctypes.byref(lc), ctypes.byref(ec), ctypes.byref(fr), ctypes.byref(sp),
    )
    if rc != 0:
        raise RuntimeError(f"ls_eval_policy_crn failed: {rc}")
    return {
        "avg_cost": float(ac.value), "hold_cost": float(hc.value),
        "lost_cost": float(lc.value), "exp_cost": float(ec.value),
        "fill_rate": float(fr.value), "stockout_prob": float(sp.value),
    }
